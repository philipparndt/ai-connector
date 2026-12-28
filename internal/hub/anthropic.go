package hub

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"regexp"
	"slices"
	"strings"
)

// POST /v1/messages and /v1/messages/count_tokens (docs/api.md): Anthropic's Messages API, for Claude Code
// (`ai-connector claude`) and the Anthropic SDKs. A request is translated into a chat completion's (openai.go) and
// runs the same way — a chat job on a worker (placeChat, chatRun.run) — and its answer is written back as Anthropic's
// message or event stream.

type msgRequest struct {
	Model         string          `json:"model"`
	System        json.RawMessage `json:"system"` // a text or text blocks
	Messages      []msgMessage    `json:"messages"`
	Tools         []msgTool       `json:"tools"`
	ToolChoice    *msgToolChoice  `json:"tool_choice"`
	MaxTokens     int             `json:"max_tokens"`
	Temperature   *float64        `json:"temperature"`
	TopP          *float64        `json:"top_p"`
	TopK          int             `json:"top_k"`
	StopSequences []string        `json:"stop_sequences"`
	Stream        bool            `json:"stream"`
	Thinking      *struct {
		Type string `json:"type"` // enabled, adaptive (on), disabled; budget_tokens is not used
	} `json:"thinking"`
	// metadata, service_tier, container, mcp_servers …: not used
}

type msgMessage struct {
	Role    string          `json:"role"`
	Content json.RawMessage `json:"content"` // a text or blocks
}

type msgBlock struct {
	Type   string `json:"type"`
	Text   string `json:"text"`
	Source *struct {
		Type      string `json:"type"`
		MediaType string `json:"media_type"`
		Data      string `json:"data"`
	} `json:"source"`
	ID        string          `json:"id"`    // tool_use
	Name      string          `json:"name"`  // tool_use
	Input     json.RawMessage `json:"input"` // tool_use
	ToolUseID string          `json:"tool_use_id"`
	Content   json.RawMessage `json:"content"` // tool_result: a text or blocks
	IsError   bool            `json:"is_error"`
}

type msgTool struct {
	Type        string          `json:"type"` // "" or "custom"; Anthropic's server tools (web_search_…) are left out
	Name        string          `json:"name"`
	Description string          `json:"description"`
	InputSchema json.RawMessage `json:"input_schema"`
}

type msgToolChoice struct {
	Type string `json:"type"` // auto, any, tool, none
	Name string `json:"name"`
}

// msgBlocks reads a content that is a text or blocks.
func msgBlocks(raw json.RawMessage) ([]msgBlock, error) {
	raw = bytes.TrimSpace(raw)
	if len(raw) == 0 || string(raw) == "null" {
		return nil, nil
	}
	var s string
	if json.Unmarshal(raw, &s) == nil {
		return []msgBlock{{Type: "text", Text: s}}, nil
	}
	var bs []msgBlock
	if err := json.Unmarshal(raw, &bs); err != nil {
		return nil, fmt.Errorf("content is a text or a list of blocks")
	}
	return bs, nil
}

// imagePart is an image block as a chat completion's image_url part (a data: URL).
func imagePart(b msgBlock) (map[string]any, error) {
	if b.Source == nil || b.Source.Type != "base64" {
		return nil, fmt.Errorf("images are sent as base64 (source.type \"base64\"); URLs are not fetched")
	}
	return map[string]any{"type": "image_url", "image_url": map[string]string{
		"url": "data:" + b.Source.MediaType + ";base64," + b.Source.Data}}, nil
}

// chat is the request as a chat completion's. A user message's tool_result blocks become tool messages (before the
// rest of it, where Anthropic has them), its images image_url parts; an image in a tool result goes with the user
// message after it. thinking and redacted_thinking blocks (earlier turns) and blocks of other types are dropped.
func (m *msgRequest) chat() (*chatRequest, *apiError) {
	c := &chatRequest{Model: m.Model, Stream: m.Stream, Temperature: m.Temperature, TopP: m.TopP, MaxTokens: m.MaxTokens}
	if m.Thinking != nil && (m.Thinking.Type == "enabled" || m.Thinking.Type == "adaptive") {
		c.Think = json.RawMessage("true")
	}
	sys, err := msgBlocks(m.System)
	if err != nil {
		return nil, badRequest("system: %v", err)
	}
	var texts []string
	for _, b := range sys {
		if b.Type == "text" && b.Text != "" { // cache_control is not used
			texts = append(texts, b.Text)
		}
	}
	if len(texts) > 0 {
		c.Messages = append(c.Messages, chatMessage{Role: "system", Content: jsonOf(strings.Join(texts, "\n\n"))})
	}
	for i, msg := range m.Messages {
		if msg.Role != "user" && msg.Role != "assistant" && msg.Role != "system" {
			return nil, badRequest("messages[%d]: the role is user, assistant or system (not %q)", i, msg.Role)
		}
		blocks, err := msgBlocks(msg.Content)
		if err != nil {
			return nil, badRequest("messages[%d]: %v", i, err)
		}
		if msg.Role == "system" { // Claude Code puts notes between the turns as system messages: kept in their place
			var text []string
			for _, b := range blocks {
				if b.Type == "text" && b.Text != "" {
					text = append(text, b.Text)
				}
			}
			if len(text) > 0 {
				c.Messages = append(c.Messages, chatMessage{Role: "system", Content: jsonOf(strings.Join(text, "\n\n"))})
			}
			continue
		}
		if msg.Role == "assistant" {
			out := chatMessage{Role: "assistant"}
			var text []string
			for _, b := range blocks {
				switch b.Type {
				case "text":
					text = append(text, b.Text)
				case "tool_use":
					tc := chatToolCall{ID: b.ID}
					tc.Function.Name = b.Name
					args := bytes.TrimSpace(b.Input)
					if len(args) == 0 || string(args) == "null" {
						args = []byte("{}")
					}
					tc.Function.Arguments = jsonOf(string(args))
					out.ToolCalls = append(out.ToolCalls, tc)
				}
			}
			out.Content = jsonOf(strings.Join(text, "\n"))
			c.Messages = append(c.Messages, out)
			continue
		}
		var parts []map[string]any
		images := false
		for _, b := range blocks {
			switch b.Type {
			case "text":
				parts = append(parts, map[string]any{"type": "text", "text": b.Text})
			case "image":
				p, err := imagePart(b)
				if err != nil {
					return nil, badRequest("messages[%d]: %v", i, err)
				}
				parts, images = append(parts, p), true
			case "tool_result":
				inner, err := msgBlocks(b.Content)
				if err != nil {
					return nil, badRequest("messages[%d]: tool_result: %v", i, err)
				}
				var res []string
				if b.IsError {
					res = append(res, "Error:")
				}
				for _, ib := range inner {
					switch ib.Type {
					case "text":
						res = append(res, ib.Text)
					case "image":
						p, err := imagePart(ib)
						if err != nil {
							return nil, badRequest("messages[%d]: tool_result: %v", i, err)
						}
						parts, images = append(parts, p), true
						res = append(res, "(an image: in the next user message)")
					}
				}
				c.Messages = append(c.Messages, chatMessage{Role: "tool", ToolCallID: b.ToolUseID, Content: jsonOf(strings.Join(res, "\n"))})
			}
		}
		switch {
		case images:
			b, _ := json.Marshal(parts)
			c.Messages = append(c.Messages, chatMessage{Role: "user", Content: b})
		case len(parts) > 0 || len(blocks) == 0:
			var text []string
			for _, p := range parts {
				text = append(text, p["text"].(string))
			}
			c.Messages = append(c.Messages, chatMessage{Role: "user", Content: jsonOf(strings.Join(text, "\n"))})
		}
	}
	if !slices.ContainsFunc(m.Messages, func(msg msgMessage) bool { return msg.Role == "user" }) {
		return nil, badRequest("messages: no user message")
	}
	tc := m.ToolChoice
	if tc != nil && tc.Type == "none" {
		c.ToolChoice = json.RawMessage(`"none"`)
	}
	for _, t := range m.Tools {
		if t.Type != "" && t.Type != "custom" {
			continue
		}
		if tc != nil && tc.Type == "tool" && t.Name != tc.Name { // the one tool asked for is the one offered
			continue
		}
		ct := chatTool{Type: "function"}
		ct.Function.Name, ct.Function.Description, ct.Function.Parameters = t.Name, t.Description, t.InputSchema
		c.Tools = append(c.Tools, ct)
	}
	return c, nil
}

func jsonOf(s string) json.RawMessage {
	b, _ := json.Marshal(s)
	return b
}

// job is the request's chat job for the model.
func (m *msgRequest) job(model string) (map[string]any, *apiError) {
	c, e := m.chat()
	if e != nil {
		return nil, e
	}
	job, e := c.job(model)
	if e != nil {
		return nil, e
	}
	if m.TopK > 0 {
		job["topK"] = m.TopK
	}
	return job, nil
}

// estimateTokens is a rough count of a job's input tokens (about 4 bytes of text a token, an image ~1000): the
// workers count only when they run, so count_tokens and message_start can only estimate.
func estimateTokens(job map[string]any) int {
	n := 0
	msgs, _ := job["messages"].([]map[string]any)
	for _, m := range msgs {
		s, _ := m["content"].(string)
		n += 4 + len(s)/4
		if ims, ok := m["images"].([]map[string]string); ok {
			n += 1000 * len(ims)
		}
		if calls, ok := m["toolCalls"].([]map[string]string); ok {
			for _, c := range calls {
				n += (len(c["name"]) + len(c["arguments"])) / 4
			}
		}
	}
	tools, _ := job["tools"].([]map[string]any)
	b, _ := json.Marshal(tools)
	if len(tools) > 0 {
		n += len(b) / 4
	}
	return n
}

// msgModel is the model a name means: a name that no worker knows and that begins with "claude-" (Claude Code's
// own: claude-sonnet-…, claude-haiku-…) is the default chat model, so that Claude Code's background calls run too.
// Others stay as they are (claude-code/* is Claude Code).
func (s *Server) msgModel(ctx context.Context, name string) string {
	n := strings.ToLower(strings.TrimSpace(name))
	if !strings.HasPrefix(n, "claude-") || strings.HasPrefix(n, claudePrefix) {
		return name
	}
	routed, _ := s.fleet.pick(ctx)
	models := fleetModels(routed)
	if _, ok := findModel(models, name); ok {
		return name
	}
	if fm, ok := defaultChat(models); ok {
		return fm.ID
	}
	return name
}

// dropImages replaces a job's images by a note (a model without the capability): Claude Code sends screenshots it
// reads with its tools, which should not end the session.
func dropImages(job map[string]any, model string) {
	msgs, _ := job["messages"].([]map[string]any)
	for _, m := range msgs {
		ims, ok := m["images"].([]map[string]string)
		if !ok {
			continue
		}
		text, _ := m["content"].(string)
		for _, im := range ims {
			text = strings.ReplaceAll(text, "["+im["id"]+"]", "(an image, omitted: "+model+" does not take images)")
		}
		m["content"] = text
		delete(m, "images")
	}
}

// v1Messages: POST /v1/messages.
func (s *Server) v1Messages(w http.ResponseWriter, r *http.Request) {
	var req msgRequest
	if e := readBody(w, r, &req); e != nil {
		e.anthropic(w)
		return
	}
	if strings.TrimSpace(req.Model) == "" {
		badRequest("model: Field required").anthropic(w)
		return
	}
	if _, e := req.job(""); e != nil { // a bad request is told before a worker is looked for
		e.anthropic(w)
		return
	}
	run, e := s.placeChat(r.Context(), s.msgModel(r.Context(), req.Model), chatFor{userOf(r), viaOf(r)})
	if e != nil {
		e.anthropic(w)
		return
	}
	job, _ := req.job(run.model)
	if !run.images && jobHasImages(job) {
		dropImages(job, run.model)
	}
	if c, ok := clientOf(r); ok {
		job["client"], job["clientId"] = c.Name, c.ID
	}
	feed := s.fleet.followJob() // before the job exists: none of its events is missed
	defer feed.close()
	a := &msgAnswer{run: run, stops: req.StopSequences, limit: req.MaxTokens, input: estimateTokens(job)}
	if req.Stream {
		a.stream(w, r, feed, job)
		return
	}
	var thought, text strings.Builder
	j, e := a.answer(r.Context(), feed, job, chatHooks{}, func(isThought bool, s string) {
		if isThought {
			thought.WriteString(s)
		} else {
			text.WriteString(s)
		}
	})
	if e != nil {
		if r.Context().Err() == nil {
			e.anthropic(w)
		}
		return
	}
	content := []map[string]any{}
	if thought.Len() > 0 {
		content = append(content, map[string]any{"type": "thinking", "thinking": thought.String(), "signature": ""})
	}
	uses := a.toolUses(j)
	if text.Len() > 0 || len(uses) == 0 {
		content = append(content, map[string]any{"type": "text", "text": text.String()})
	}
	for _, u := range uses {
		content = append(content, map[string]any{"type": "tool_use", "id": u.id, "name": u.name, "input": u.input})
	}
	reason, seq := a.stopReason(j)
	writeJSON(w, http.StatusOK, map[string]any{
		"id": a.id(), "type": "message", "role": "assistant", "model": run.model, "content": content,
		"stop_reason": reason, "stop_sequence": seq, "usage": a.usage(j),
	})
}

// v1CountTokens: POST /v1/messages/count_tokens — an estimate (estimateTokens): nothing runs a tokenizer here.
func (s *Server) v1CountTokens(w http.ResponseWriter, r *http.Request) {
	var req msgRequest
	if e := readBody(w, r, &req); e != nil {
		e.anthropic(w)
		return
	}
	job, e := req.job(req.Model)
	if e != nil {
		e.anthropic(w)
		return
	}
	writeJSON(w, http.StatusOK, map[string]int{"input_tokens": estimateTokens(job)})
}

// msgAnswer is one /v1/messages answer: its job's run, cut at a stop sequence.
type msgAnswer struct {
	run   *chatRun
	stops []string
	limit int // max_tokens
	input int // the input tokens as estimated
	// after answer:
	stopped string // the stop sequence that ended the answer
	out     int    // bytes of text passed on
}

var notIDChars = regexp.MustCompile(`[^A-Za-z0-9_-]+`)

// id is the message's id: msg_ and the job's.
func (a *msgAnswer) id() string { return "msg_" + notIDChars.ReplaceAllString(a.run.id, "_") }

// answer runs the job and passes its text on, thought and answer apart (emit). When the answer reaches a stop
// sequence, it ends there: the rest is not passed on and the job is canceled. The job is nil then if the worker
// cannot be asked for it.
func (a *msgAnswer) answer(ctx context.Context, feed *jobFeed, job map[string]any, h chatHooks,
	emit func(thought bool, s string)) (*chatJob, *apiError) {
	runCtx, cancel := context.WithCancel(ctx)
	defer cancel()
	var held string // the end of the answer that may begin a stop sequence
	pass := func(thought bool, s string) {
		a.out += len(s)
		emit(thought, s)
	}
	sp := &thinkSplit{emit: func(thought bool, s string) {
		if a.stopped != "" {
			return
		}
		if thought || len(a.stops) == 0 {
			pass(thought, s)
			return
		}
		held += s
		cut, seq := -1, ""
		for _, st := range a.stops {
			if i := strings.Index(held, st); st != "" && i >= 0 && (cut < 0 || i < cut) {
				cut, seq = i, st
			}
		}
		if cut >= 0 {
			if cut > 0 {
				pass(false, held[:cut])
			}
			held, a.stopped = "", seq
			cancel()
			return
		}
		keep := 0
		for _, st := range a.stops {
			keep = max(keep, partialTag(held, st))
		}
		if n := len(held) - keep; n > 0 {
			pass(false, held[:n])
			held = held[n:]
		}
	}}
	h.text = sp.write
	j, e := a.run.run(runCtx, feed, job, h)
	if a.stopped != "" {
		if j == nil && ctx.Err() == nil {
			j, _ = a.run.get(ctx) // canceled: its counts so far
		}
		return j, nil
	}
	if e != nil {
		return nil, e
	}
	sp.flush()
	if held != "" {
		pass(false, held)
	}
	if e := j.failure(); e != nil {
		return nil, e
	}
	return j, nil
}

// stopReason: tool_use, max_tokens, stop_sequence (with it) or end_turn.
func (a *msgAnswer) stopReason(j *chatJob) (string, any) {
	switch {
	case a.stopped != "":
		return "stop_sequence", a.stopped
	case j != nil && j.finishReason(a.limit) == "tool_calls":
		return "tool_use", nil
	case j != nil && j.finishReason(a.limit) == "length":
		return "max_tokens", nil
	}
	return "end_turn", nil
}

// usage: the worker's counts (the estimate for a job that could not be asked after a stop sequence).
func (a *msgAnswer) usage(j *chatJob) map[string]int {
	in, out := a.input, a.out/4
	if j != nil && j.stat("promptTokens") > 0 {
		in, out = j.stat("promptTokens"), j.stat("tokens")
	}
	return map[string]int{"input_tokens": in, "output_tokens": out}
}

type toolUse struct {
	id, name string
	input    json.RawMessage
}

// toolUses are the job's tool calls as tool_use blocks: ids toolu_<job>_<n>, unique in a conversation (a worker's
// own may repeat: call_0 …), and the input an object.
func (a *msgAnswer) toolUses(j *chatJob) []toolUse {
	if j == nil || a.stopped != "" {
		return nil
	}
	var out []toolUse
	for i, c := range j.Result.ToolCalls {
		in := json.RawMessage(strings.TrimSpace(c.Arguments))
		var obj map[string]any
		if json.Unmarshal(in, &obj) != nil || obj == nil {
			in = json.RawMessage("{}")
		}
		out = append(out, toolUse{id: fmt.Sprintf("toolu_%s_%d", notIDChars.ReplaceAllString(a.run.id, "_"), i), name: c.Name, input: in})
	}
	return out
}

// stream answers as Anthropic's server-sent events: message_start, per content block content_block_start, its
// deltas and content_block_stop, then message_delta (stop_reason, usage) and message_stop. The stream opens before
// the job is submitted (": ping" comments while it waits); a failure from then on is an error event.
func (a *msgAnswer) stream(w http.ResponseWriter, r *http.Request, feed *jobFeed, job map[string]any) {
	fl, _ := w.(http.Flusher)
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("X-Accel-Buffering", "no")
	flush := func() {
		if fl != nil {
			fl.Flush()
		}
	}
	send := func(event string, v map[string]any) {
		v["type"] = event
		b, _ := json.Marshal(v)
		fmt.Fprintf(w, "event: %s\ndata: %s\n\n", event, b)
		flush()
	}
	ping := func() {
		io.WriteString(w, ": ping\n\n")
		flush()
	}
	w.WriteHeader(http.StatusOK)
	ping()
	index, open := -1, "" // the content block that is open ("thinking", "text"; "" none)
	closeBlock := func() {
		if open != "" {
			send("content_block_stop", map[string]any{"index": index})
			open = ""
		}
	}
	openBlock := func(typ string, block map[string]any) {
		closeBlock()
		index++
		open = typ
		send("content_block_start", map[string]any{"index": index, "content_block": block})
	}
	j, e := a.answer(r.Context(), feed, job, chatHooks{
		started: func() {
			send("message_start", map[string]any{"message": map[string]any{
				"id": a.id(), "type": "message", "role": "assistant", "model": a.run.model, "content": []any{},
				"stop_reason": nil, "stop_sequence": nil, "usage": map[string]int{"input_tokens": a.input, "output_tokens": 0}}})
		},
		tick: func(string) { ping() }, // while it waits in the queue or loads its model
	}, func(thought bool, s string) {
		if thought {
			if open != "thinking" {
				openBlock("thinking", map[string]any{"type": "thinking", "thinking": "", "signature": ""})
			}
			send("content_block_delta", map[string]any{"index": index, "delta": map[string]any{"type": "thinking_delta", "thinking": s}})
			return
		}
		if open != "text" {
			openBlock("text", map[string]any{"type": "text", "text": ""})
		}
		send("content_block_delta", map[string]any{"index": index, "delta": map[string]any{"type": "text_delta", "text": s}})
	})
	if e != nil {
		if r.Context().Err() == nil {
			send("error", map[string]any{"error": e.anthropicError()})
		}
		return
	}
	uses := a.toolUses(j)
	if index < 0 && len(uses) == 0 { // an empty answer is still a text block
		openBlock("text", map[string]any{"type": "text", "text": ""})
	}
	closeBlock()
	for _, u := range uses {
		index++
		send("content_block_start", map[string]any{"index": index, "content_block": map[string]any{
			"type": "tool_use", "id": u.id, "name": u.name, "input": map[string]any{}}})
		send("content_block_delta", map[string]any{"index": index, "delta": map[string]any{"type": "input_json_delta", "partial_json": string(u.input)}})
		send("content_block_stop", map[string]any{"index": index})
	}
	reason, seq := a.stopReason(j)
	send("message_delta", map[string]any{"delta": map[string]any{"stop_reason": reason, "stop_sequence": seq}, "usage": a.usage(j)})
	send("message_stop", map[string]any{})
}

// ---------- errors ----------

// anthropic: {"type":"error","error":{"type","message"}} with the error's status.
func (e *apiError) anthropic(w http.ResponseWriter) {
	writeJSON(w, e.status, map[string]any{"type": "error", "error": e.anthropicError()})
}

// anthropicError is the error object: its type from the status.
func (e *apiError) anthropicError() map[string]string {
	typ := "api_error"
	switch e.status {
	case http.StatusBadRequest:
		typ = "invalid_request_error"
	case http.StatusUnauthorized:
		typ = "authentication_error"
	case http.StatusForbidden:
		typ = "permission_error"
	case http.StatusNotFound:
		typ = "not_found_error"
	case http.StatusRequestEntityTooLarge:
		typ = "request_too_large"
	case http.StatusTooManyRequests:
		typ = "rate_limit_error"
	case http.StatusServiceUnavailable:
		typ = "overloaded_error" // no worker connected (yet): Claude Code tries again
	}
	return map[string]string{"type": typ, "message": e.message}
}
