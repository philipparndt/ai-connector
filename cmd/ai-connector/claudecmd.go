package main

// ai-connector claude: Claude Code on this computer's local model. It finds the running `ai-connector local` (the
// discovery file: its address and the apps' client token), asks it for its default chat model and starts `claude`
// with Anthropic's settings pointing at it: the hub answers Anthropic's Messages API (/v1/messages, docs/api.md).

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/philipparndt/ai-connector/internal/engine"
	"github.com/philipparndt/ai-connector/internal/llm"
)

const claudeUsage = `ai-connector claude — Claude Code on this computer's local model

usage:
  ai-connector claude [--model NAME] [--print-env] [--] [claude args…]

  --model NAME   the model (default: the default chat model of the ai-connector local that runs, as GET /v1/models
                 names it)
  --print-env    print the environment as export lines instead of starting Claude Code (for another shell or
                 tool); they hold the apps' client token of this computer's ai-connector local

It finds the running ai-connector local (its address changes with every start) and starts claude with
ANTHROPIC_BASE_URL, ANTHROPIC_AUTH_TOKEN and every ANTHROPIC_*_MODEL set to it and its model (ANTHROPIC_API_KEY
unset). The arguments after its own flags (or after --) go to claude as they are.
`

// claudeOptions are the command's own flags and the arguments for claude.
type claudeOptions struct {
	model    string
	printEnv bool
	help     bool
	args     []string
}

// parseClaudeArgs takes the command's flags from the front of args; the first other argument (or --) begins
// claude's, so its own --model, --help … stay claude's after it.
func parseClaudeArgs(args []string) (claudeOptions, error) {
	var o claudeOptions
	for i := 0; i < len(args); i++ {
		a := args[i]
		switch {
		case a == "--":
			o.args = args[i+1:]
			return o, nil
		case a == "-h" || a == "-help" || a == "--help":
			o.help = true
		case a == "--print-env" || a == "-print-env":
			o.printEnv = true
		case a == "--model" || a == "-model":
			if i+1 >= len(args) || args[i+1] == "" {
				return o, errors.New("--model needs a model name (ai-connector claude --help)")
			}
			i++
			o.model = args[i]
		case strings.HasPrefix(a, "--model=") || strings.HasPrefix(a, "-model="):
			if o.model = a[strings.Index(a, "=")+1:]; o.model == "" {
				return o, errors.New("--model needs a model name (ai-connector claude --help)")
			}
		default:
			o.args = args[i:]
			return o, nil
		}
	}
	return o, nil
}

// claudeEnvVars are what Claude Code is started with: the local hub, its token, the model for every role and its
// context window (Claude Code does not know the local model's: it would assume 1M tokens and compact too late; the
// built-in model takes llm.MaxPromptTokens).
func claudeEnvVars(base, token, model string) map[string]string {
	return map[string]string{
		"CLAUDE_CODE_MAX_CONTEXT_TOKENS":           strconv.Itoa(llm.MaxPromptTokens),
		"ANTHROPIC_BASE_URL":                       base,
		"ANTHROPIC_AUTH_TOKEN":                     token,
		"ANTHROPIC_MODEL":                          model,
		"ANTHROPIC_DEFAULT_OPUS_MODEL":             model,
		"ANTHROPIC_DEFAULT_SONNET_MODEL":           model,
		"ANTHROPIC_DEFAULT_HAIKU_MODEL":            model,
		"ANTHROPIC_SMALL_FAST_MODEL":               model,
		"CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
	}
}

// claudeEnv is environ with the variables set (replacing what it had of them) and ANTHROPIC_API_KEY removed (it
// would take precedence over the token).
func claudeEnv(environ []string, base, token, model string) []string {
	vars := claudeEnvVars(base, token, model)
	var out []string
	for _, kv := range environ {
		k, _, _ := strings.Cut(kv, "=")
		if k == "CLAUDE_CODE_MAX_CONTEXT_TOKENS" { // the person's own window wins (another runtime's model)
			delete(vars, k)
		}
		if _, ours := vars[k]; ours || k == "ANTHROPIC_API_KEY" {
			continue
		}
		out = append(out, kv)
	}
	for _, k := range sortedKeys(vars) {
		out = append(out, k+"="+vars[k])
	}
	return out
}

// exportLines are the variables as a POSIX shell sets them (--print-env).
func exportLines(base, token, model string) string {
	vars := claudeEnvVars(base, token, model)
	var b strings.Builder
	b.WriteString("unset ANTHROPIC_API_KEY\n")
	for _, k := range sortedKeys(vars) {
		fmt.Fprintf(&b, "export %s=%s\n", k, shellQuote(vars[k]))
	}
	return b.String()
}

func sortedKeys(m map[string]string) []string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	return keys
}

// shellQuote is s in single quotes, for a POSIX shell (a quote in it ends the quoting, escaped, and begins it again).
func shellQuote(s string) string {
	return "'" + strings.ReplaceAll(s, "'", `'\''`) + "'"
}

// defaultChatModel asks the hub at base for its default chat model: the one GET /v1/models marks "default", else
// the first chat model that is not Claude Code or OpenRouter's (a session's code goes to a cloud only when
// someone chose that: --model).
func defaultChatModel(base, token string) (string, error) {
	req, _ := http.NewRequest(http.MethodGet, base+"/v1/models", nil)
	req.Header.Set("Authorization", "Bearer "+token)
	res, err := (&http.Client{Timeout: 10 * time.Second}).Do(req)
	if err != nil {
		return "", fmt.Errorf("ai-connector local at %s: %w", base, err)
	}
	defer res.Body.Close()
	if res.StatusCode != http.StatusOK {
		return "", fmt.Errorf("ai-connector local at %s: its models: %s", base, res.Status)
	}
	var out struct {
		Data []struct {
			ID      string `json:"id"`
			Kind    string `json:"kind"`
			Default bool   `json:"default"`
		} `json:"data"`
	}
	if err := json.NewDecoder(io.LimitReader(res.Body, 4<<20)).Decode(&out); err != nil {
		return "", fmt.Errorf("ai-connector local at %s: its models: %w", base, err)
	}
	first := ""
	for _, m := range out.Data {
		if m.Default {
			return m.ID, nil
		}
		if first == "" && m.Kind == "chat" && !strings.HasPrefix(m.ID, "claude-code/") && !strings.HasPrefix(m.ID, engine.BackendOpenRouter+"/") {
			first = m.ID
		}
	}
	if first == "" {
		return "", errors.New("ai-connector local has no chat model on this computer: download one in its console " +
			"(ai-connector ui), or name one with --model")
	}
	return first, nil
}

func claudeCommand(args []string) error {
	o, err := parseClaudeArgs(args)
	if err != nil {
		return err
	}
	if o.help {
		fmt.Print(claudeUsage)
		return nil
	}
	root := engine.ConfigDir()
	base, err := runningLocal(root, filepath.Join(root, "local"))
	if err != nil {
		return err
	}
	info, err := readLocalAI(root)
	if err != nil || info.Token == "" {
		return fmt.Errorf("the apps' token of ai-connector local (%s): %v", filepath.Join(root, localAIFile), err)
	}
	model := o.model
	if model == "" {
		if model, err = defaultChatModel(base, info.Token); err != nil {
			return err
		}
	}
	if o.printEnv {
		fmt.Print(exportLines(base, info.Token, model))
		return nil
	}
	path, err := exec.LookPath("claude")
	if err != nil {
		return errors.New("claude (Claude Code) is not on the PATH: install it with `npm install -g @anthropic-ai/claude-code` " +
			"or the native installer (https://claude.com/claude-code)")
	}
	fmt.Fprintf(os.Stderr, "Claude Code on %s (ai-connector local %s)\n", model, base)
	env := claudeEnv(os.Environ(), base, info.Token, model)
	if runtime.GOOS != "windows" {
		// Claude Code takes this process's place: the terminal and its signals are its own
		return syscall.Exec(path, append([]string{"claude"}, o.args...), env)
	}
	signal.Ignore(os.Interrupt) // Ctrl-C is Claude Code's (it gets it too)
	cmd := exec.Command(path, o.args...)
	cmd.Env = env
	cmd.Stdin, cmd.Stdout, cmd.Stderr = os.Stdin, os.Stdout, os.Stderr
	if err := cmd.Run(); err != nil {
		var exit *exec.ExitError
		if errors.As(err, &exit) {
			os.Exit(exit.ExitCode())
		}
		return err
	}
	return nil
}
