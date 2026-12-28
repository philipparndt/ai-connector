package hub

import (
	"bufio"
	"encoding/json"
	"io"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/philipparndt/ai-connector/internal/engine"
	"github.com/philipparndt/ai-connector/internal/jobs"
	"github.com/philipparndt/ai-connector/internal/llm"
	"github.com/philipparndt/ai-connector/internal/prompts"
	"github.com/philipparndt/ai-connector/internal/web"
)

// The translation: system blocks joined, tool_use and tool_result as a chat's tool turn, images as image_url parts
// (a tool result's with the next user message), thinking blocks and server tools dropped, tool_choice.
func TestMessagesTranslation(t *testing.T) {
	var req msgRequest
	err := json.Unmarshal([]byte(`{"model":"m","max_tokens":100,"top_k":20,"temperature":0.5,"thinking":{"type":"enabled","budget_tokens":1000},
		"metadata":{"user_id":"x"},"unknown":1,
		"system":[{"type":"text","text":"You are Claude Code.","cache_control":{"type":"ephemeral"}},{"type":"text","text":"Be brief."}],
		"tools":[{"name":"Read","description":"reads","input_schema":{"type":"object","properties":{"path":{"type":"string"}}}},
			{"type":"web_search_20250305","name":"web_search"}],
		"messages":[
			{"role":"user","content":"read a"},
			{"role":"assistant","content":[{"type":"thinking","thinking":"hm","signature":"s"},{"type":"redacted_thinking","data":"x"},
				{"type":"text","text":"Reading."},{"type":"tool_use","id":"toolu_1","name":"Read","input":{"path":"a"}}]},
			{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1","content":[{"type":"text","text":"A"},
				{"type":"image","source":{"type":"base64","media_type":"image/png","data":"`+pngB64+`"}}]},
				{"type":"tool_result","tool_use_id":"toolu_2","is_error":true,"content":"no such file"},
				{"type":"text","text":"and?"}]}]}`), &req)
	if err != nil {
		t.Fatal(err)
	}
	job, e := req.job("m")
	if e != nil {
		t.Fatal(e)
	}
	b, _ := json.Marshal(job)
	var got engine.Request
	json.Unmarshal(b, &got)
	ms := got.Messages
	if len(ms) != 6 || ms[0].Role != "system" || ms[0].Content != "You are Claude Code.\n\nBe brief." ||
		ms[1].Role != "user" || ms[1].Content != "read a" ||
		ms[2].Role != "assistant" || ms[2].Content != "Reading." ||
		len(ms[2].ToolCalls) != 1 || ms[2].ToolCalls[0] != (llm.ToolCall{ID: "toolu_1", Name: "Read", Arguments: `{"path":"a"}`}) ||
		ms[3].Role != "tool" || ms[3].ToolCallID != "toolu_1" || ms[3].Content != "A\n(an image: in the next user message)" ||
		ms[4].Role != "tool" || ms[4].ToolCallID != "toolu_2" || ms[4].Content != "Error:\nno such file" ||
		ms[5].Role != "user" || ms[5].Content != "[image-1]\nand?" || len(ms[5].Images) != 1 || ms[5].Images[0].MIME != "image/png" {
		t.Fatalf("messages %s", b)
	}
	if !got.Think || got.MaxTokens != 100 || got.TopK != 20 || got.Temperature != 0.5 || len(got.Tools) != 1 || got.Tools[0].Name != "Read" ||
		!strings.Contains(string(got.Tools[0].Parameters), "path") {
		t.Fatalf("job %s", b)
	}

	// a system message between the turns (Claude Code's notes) stays in its place
	var mid msgRequest
	json.Unmarshal([]byte(`{"model":"m","messages":[{"role":"user","content":"a"},{"role":"assistant","content":"b"},
		{"role":"system","content":[{"type":"text","text":"note"}]},{"role":"user","content":"c"}]}`), &mid)
	if job, e := mid.job("m"); e != nil {
		t.Fatal(e)
	} else {
		b, _ := json.Marshal(job)
		var r engine.Request
		json.Unmarshal(b, &r)
		if len(r.Messages) != 4 || r.Messages[2].Role != "system" || r.Messages[2].Content != "note" || r.Messages[3].Content != "c" {
			t.Fatalf("system between the turns: %s", b)
		}
	}

	// tool_choice: none drops the tools, tool offers the one
	for choice, want := range map[string]int{`{"type":"none"}`: 0, `{"type":"tool","name":"B"}`: 1, `{"type":"any"}`: 2} {
		var r msgRequest
		json.Unmarshal([]byte(`{"model":"m","tool_choice":`+choice+`,"tools":[{"name":"A"},{"name":"B"}],"messages":[{"role":"user","content":"x"}]}`), &r)
		job, _ := r.job("m")
		tools, _ := job["tools"].([]map[string]any)
		if len(tools) != want || want == 1 && tools[0]["name"] != "B" {
			t.Errorf("%s: %v", choice, tools)
		}
	}

	// refused
	for _, body := range []string{
		`{"model":"m","messages":[]}`,
		`{"model":"m","messages":[{"role":"system","content":"x"}]}`,
		`{"model":"m","messages":[{"role":"user","content":[{"type":"image","source":{"type":"url","url":"https://x/a.png"}}]}]}`,
		`{"model":"m","messages":[{"role":"user","content":42}]}`,
	} {
		var r msgRequest
		json.Unmarshal([]byte(body), &r)
		if _, e := r.job("m"); e == nil || e.status != 400 {
			t.Errorf("%s: %v", body, e)
		}
	}
}

// startMsgMac connects a worker with a chat model on its disk (the default chat model).
func startMsgMac(t *testing.T, base, token string) *fakeChat {
	t.Helper()
	cat := &engine.Catalog{Models: []*engine.Model{
		{ID: "qwen3.6-35b-a3b", Name: "Qwen3.6", Kind: engine.Chat, Backend: "fakechat", Size: gib, Here: true},
	}}
	chat := &fakeChat{}
	dir := t.TempDir()
	mgr := jobs.New(cat, []engine.Backend{chat}, dir)
	api := (&web.Server{Jobs: mgr, Prompts: prompts.Open(dir), Version: "test"}).Handler()
	stop, _ := connectWorkerWith(t, base, token, withRAM(api, 64))
	t.Cleanup(func() {
		stop()
		for deadline := time.Now().Add(3 * time.Second); time.Now().Before(deadline) && !mgr.Settled(); time.Sleep(5 * time.Millisecond) {
		}
	})
	return chat
}

// anthropicError reads {"type":"error","error":{"type","message"}}.
func anthropicError(t *testing.T, b []byte) string {
	t.Helper()
	var e struct {
		Type  string
		Error struct{ Type, Message string }
	}
	if err := json.Unmarshal(b, &e); err != nil || e.Type != "error" || e.Error.Type == "" || e.Error.Message == "" {
		t.Fatalf("not an Anthropic error: %s", b)
	}
	return e.Error.Type
}

type msgEvent struct {
	event string
	data  map[string]any
}

// msgEvents reads an Anthropic event stream.
func msgEvents(t *testing.T, r *http.Response) []msgEvent {
	t.Helper()
	defer r.Body.Close()
	var out []msgEvent
	sc := bufio.NewScanner(r.Body)
	sc.Buffer(nil, 1<<20)
	event := ""
	for sc.Scan() {
		line := sc.Text()
		if e, ok := strings.CutPrefix(line, "event: "); ok {
			event = e
		} else if d, ok := strings.CutPrefix(line, "data: "); ok {
			var v map[string]any
			if err := json.Unmarshal([]byte(d), &v); err != nil || v["type"] != event {
				t.Fatalf("event %s: %s", event, d)
			}
			out = append(out, msgEvent{event, v})
		}
	}
	return out
}

// /v1/messages: auth with either header, the answer whole or streamed (thinking, text, tool_use), Claude Code's
// model names to the default chat model, stop sequences, errors in Anthropic's shape.
func TestMessagesAPI(t *testing.T) {
	defer func(d time.Duration) { chatPoll = d }(chatPoll)
	chatPoll = 200 * time.Millisecond
	_, srv := newHub(t, t.TempDir())
	base := srv.URL
	device := signIn(t, base, "laptop")
	_, token := makeClient(t, base, device, "claude")
	_, wtok := enroll(t, base, device, "Mac")
	chat := startMsgMac(t, base, wtok)

	post := func(header, tok, path, body string) (int, []byte) {
		t.Helper()
		req, _ := http.NewRequest("POST", base+path, strings.NewReader(body))
		if header == "x-api-key" {
			req.Header.Set("x-api-key", tok)
		} else if tok != "" {
			req.Header.Set("Authorization", "Bearer "+tok)
		}
		req.Header.Set("anthropic-version", "2023-06-01")
		r, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		defer r.Body.Close()
		b, _ := io.ReadAll(r.Body)
		return r.StatusCode, b
	}

	// not streamed, x-api-key, a Claude model name, thinking on
	c, b := post("x-api-key", token, "/v1/messages?beta=true", `{"model":"claude-sonnet-4-5-20250929","max_tokens":100,
		"thinking":{"type":"enabled","budget_tokens":50},"system":"be brief","messages":[{"role":"user","content":"hi"}]}`)
	var res struct {
		ID, Type, Role, Model string
		Content               []map[string]any
		StopReason            string  `json:"stop_reason"`
		StopSequence          *string `json:"stop_sequence"`
		Usage                 map[string]int
	}
	json.Unmarshal(b, &res)
	if c != 200 || !strings.HasPrefix(res.ID, "msg_") || res.Type != "message" || res.Role != "assistant" ||
		res.Model != "qwen3.6-35b-a3b" || len(res.Content) != 2 ||
		res.Content[0]["type"] != "thinking" || res.Content[0]["thinking"] != "Let me think." ||
		res.Content[1]["type"] != "text" || res.Content[1]["text"] != "Hello!" || res.StopReason != "end_turn" ||
		res.Usage["input_tokens"] != 7 || res.Usage["output_tokens"] != 5 {
		t.Fatalf("message %d %s", c, b)
	}
	if got := chat.last(); !got.Think || got.Client != "claude" || got.MaxTokens != 100 || got.Messages[0].Content != "be brief" {
		t.Fatalf("job %+v", got)
	}

	// not streamed, Bearer, a tool call
	c, b = post("bearer", token, "/v1/messages", `{"model":"qwen3.6","max_tokens":1000,
		"tools":[{"name":"get_weather","input_schema":{"type":"object"}}],"messages":[{"role":"user","content":"w?"}]}`)
	res.Content = nil
	json.Unmarshal(b, &res)
	if c != 200 || res.StopReason != "tool_use" || len(res.Content) != 2 || res.Content[1]["type"] != "tool_use" ||
		!strings.HasPrefix(res.Content[1]["id"].(string), "toolu_") || res.Content[1]["name"] != "get_weather" ||
		res.Content[1]["input"].(map[string]any)["city"] != "Berlin" {
		t.Fatalf("tool use %d %s", c, b)
	}
	toolID := res.Content[1]["id"].(string)

	// streamed: the tool's result back, thinking, text, a tool_use block
	req, _ := http.NewRequest("POST", base+"/v1/messages", strings.NewReader(`{"model":"claude-haiku-4-5","max_tokens":1000,"stream":true,
		"thinking":{"type":"enabled","budget_tokens":50},"tools":[{"name":"get_weather","input_schema":{"type":"object"}}],
		"messages":[{"role":"user","content":"w?"},{"role":"assistant","content":[{"type":"tool_use","id":"`+toolID+`","name":"get_weather","input":{"city":"Berlin"}}]},
			{"role":"user","content":[{"type":"tool_result","tool_use_id":"`+toolID+`","content":"sunny"}]}]}`))
	req.Header.Set("x-api-key", token)
	r, err := http.DefaultClient.Do(req)
	if err != nil || r.StatusCode != 200 || !strings.HasPrefix(r.Header.Get("Content-Type"), "text/event-stream") {
		t.Fatalf("stream %v %v", err, r.StatusCode)
	}
	evs := msgEvents(t, r)
	var names []string
	var thought, text, args string
	for _, e := range evs {
		names = append(names, e.event)
		if d, ok := e.data["delta"].(map[string]any); ok && e.event == "content_block_delta" {
			switch d["type"] {
			case "thinking_delta":
				thought += d["thinking"].(string)
			case "text_delta":
				text += d["text"].(string)
			case "input_json_delta":
				args += d["partial_json"].(string)
			}
		}
	}
	shape := strings.Join(compact(names), ",")
	if shape != "message_start,content_block_start,content_block_delta,content_block_stop,content_block_start,content_block_delta,"+
		"content_block_stop,content_block_start,content_block_delta,content_block_stop,message_delta,message_stop" ||
		thought != "Let me think." || text != "Hello!" || args != `{"city":"Berlin"}` {
		t.Fatalf("events %s %q %q %q", shape, thought, text, args)
	}
	start := evs[0].data["message"].(map[string]any)
	if !strings.HasPrefix(start["id"].(string), "msg_") || start["model"] != "qwen3.6-35b-a3b" {
		t.Fatalf("message_start %v", start)
	}
	var blocks []string
	for _, e := range evs {
		if e.event == "content_block_start" {
			cb := e.data["content_block"].(map[string]any)
			blocks = append(blocks, cb["type"].(string))
			if cb["type"] == "tool_use" && (!strings.HasPrefix(cb["id"].(string), "toolu_") || cb["id"] == toolID || cb["name"] != "get_weather") {
				t.Fatalf("tool_use block %v", cb)
			}
		}
	}
	md := evs[len(evs)-2].data
	if strings.Join(blocks, ",") != "thinking,text,tool_use" || md["delta"].(map[string]any)["stop_reason"] != "tool_use" ||
		md["usage"].(map[string]any)["output_tokens"] != 5.0 {
		t.Fatalf("blocks %v, message_delta %v", blocks, md)
	}
	got := chat.last()
	if len(got.Messages) != 3 || got.Messages[1].ToolCalls[0].ID != toolID || got.Messages[2].Role != "tool" ||
		got.Messages[2].ToolCallID != toolID || got.Messages[2].Content != "sunny" {
		t.Fatalf("job %+v", got.Messages)
	}

	// a stop sequence ends the answer (and the job)
	c, b = post("bearer", token, "/v1/messages", `{"model":"qwen3.6","max_tokens":100,"stop_sequences":["END"],
		"messages":[{"role":"user","content":"say:one two END three"}]}`)
	res.Content, res.StopSequence = nil, nil
	json.Unmarshal(b, &res)
	if c != 200 || res.StopReason != "stop_sequence" || res.StopSequence == nil || *res.StopSequence != "END" ||
		len(res.Content) != 1 || res.Content[0]["text"] != "one two " {
		t.Fatalf("stop sequence %d %s", c, b)
	}

	// images to a model that does not take them: a note instead (Claude Code reads screenshots with its tools)
	c, b = post("bearer", token, "/v1/messages", `{"model":"qwen3.6","max_tokens":100,"messages":[{"role":"user","content":[
		{"type":"text","text":"what is"},{"type":"image","source":{"type":"base64","media_type":"image/png","data":"`+pngB64+`"}}]}]}`)
	if got := chat.last(); c != 200 || len(got.Messages[0].Images) != 0 ||
		got.Messages[0].Content != "what is\n(an image, omitted: qwen3.6-35b-a3b does not take images)" {
		t.Fatalf("image %d %s %+v", c, b, got.Messages)
	}

	// count_tokens: an estimate
	c, b = post("x-api-key", token, "/v1/messages/count_tokens", `{"model":"claude-sonnet-4-5","messages":[{"role":"user","content":"hello there"}]}`)
	var count map[string]int
	json.Unmarshal(b, &count)
	if c != 200 || count["input_tokens"] <= 0 {
		t.Fatalf("count_tokens %d %s", c, b)
	}

	// errors in Anthropic's shape
	for _, x := range []struct {
		header, tok, body string
		status            int
		typ               string
	}{
		{"x-api-key", "aic_wrong", `{}`, 401, "authentication_error"},
		{"bearer", "", `{}`, 401, "authentication_error"},
		{"bearer", token, `{"messages":[{"role":"user","content":"x"}]}`, 400, "invalid_request_error"},
		{"bearer", token, `{"model":"qwen3.6","messages":[]}`, 400, "invalid_request_error"},
		{"bearer", token, `not json`, 400, "invalid_request_error"},
		{"bearer", token, `{"model":"gpt-4o","messages":[{"role":"user","content":"x"}]}`, 404, "not_found_error"},
	} {
		c, b := post(x.header, x.tok, "/v1/messages", x.body)
		if typ := anthropicError(t, b); c != x.status || typ != x.typ {
			t.Errorf("%s: %d %s", x.body, c, b)
		}
	}

	// /v1/models names the default chat model
	r = do(t, "GET", base+"/v1/models", token, nil)
	var models struct{ Data []map[string]any }
	decode(t, r, &models)
	if len(models.Data) != 1 || models.Data[0]["default"] != true {
		t.Fatalf("models %v", models.Data)
	}
}

// compact drops repeated content_block_delta events (one name for a run of them).
func compact(names []string) []string {
	var out []string
	for _, n := range names {
		if n == "content_block_delta" && len(out) > 0 && out[len(out)-1] == n {
			continue
		}
		out = append(out, n)
	}
	return out
}

// The error types by status.
func TestAnthropicErrorTypes(t *testing.T) {
	for status, want := range map[int]string{400: "invalid_request_error", 401: "authentication_error", 403: "permission_error",
		404: "not_found_error", 429: "rate_limit_error", 502: "api_error", 409: "api_error", 503: "overloaded_error"} {
		if got := (&apiError{status: status, message: "m"}).anthropicError()["type"]; got != want {
			t.Errorf("%d: %s", status, got)
		}
	}
}
