import React, { useState } from 'react';
import { Bot, Send, Sparkles, Terminal, User } from 'lucide-react';
import { api } from '../api';
import type { ReplayEvent } from '../types';

interface Props {
  activeWindow: ReplayEvent | null;
}

interface ChatMsg {
  role: 'user' | 'assistant';
  text: string;
  model?: string;
  windowId?: string | null;
}

const SUGGESTED_QUESTIONS = [
  'Why does Random Forest alone fail on unseen zero-day attacks in LOAO?',
  'How does Stage 2 Isolation Forest detect Unknown anomalies at 1% target FPR?',
  'Explain our Time-Split Macro-F1, per-class metrics, and False Alarms/Hour.',
  'What 18 behavioural features are used and why are IPs, ports, and payloads dropped?',
  'How fast and memory-efficient is this Cascade on a Raspberry Pi 4?',
];

export const AiAnalystView: React.FC<Props> = ({ activeWindow }) => {
  const [messages, setMessages] = useState<ChatMsg[]>([
    {
      role: 'assistant',
      text:
        'Connected to Gemini AI Security Analyst grounded in live rpi4-ids-gw telemetry (CSE-CIC-IDS2018 Time-Split, LOAO, 18 features, and Edge Benchmark). Ask any question about how the two-stage cascade works or inspect an active alert window.',
    },
  ]);
  const [input, setInput] = useState('');
  const [attachWindow, setAttachWindow] = useState(true);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const sendQuestion = async (q: string) => {
    const trimmed = q.trim();
    if (!trimmed || loading) return;

    const nextHistory = [...messages, { role: 'user' as const, text: trimmed }];
    setMessages(nextHistory);
    setInput('');
    setLoading(true);
    setError(null);

    try {
      const res = await api.aiAsk(
        trimmed,
        attachWindow ? activeWindow : null,
        messages.map((m) => ({ role: m.role === 'assistant' ? 'model' : 'user', text: m.text }))
      );
      setMessages((prev) => [
        ...prev,
        {
          role: 'assistant',
          text: res.answer,
          model: res.model,
          windowId: res.grounded_in_window,
        },
      ]);
    } catch (e: any) {
      setError(e?.message ?? 'Gemini API error');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
      {/* Left: Suggested Prompts & Grounding Context */}
      <div className="lg:col-span-4 space-y-4">
        <div className="rounded-lg border border-[#232838] bg-[#13161f] overflow-hidden">
          <div className="border-b border-[#232838] bg-[#191d28] px-4 py-2.5 flex items-center gap-2">
            <Sparkles className="h-4 w-4 text-blue-400" />
            <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-100">
              AI Security Analyst (Gemini)
            </h2>
          </div>
          <div className="p-4 space-y-3">
            <p className="text-xs text-slate-400 leading-relaxed">
              Every answer is grounded in verified CSE-CIC-IDS2018 metrics, LOAO generalization scores,
              and live gateway window telemetry.
            </p>

            <label className="flex items-center justify-between rounded border border-[#232838] bg-[#181c27] px-3 py-2 text-xs cursor-pointer">
              <div>
                <div className="font-medium text-slate-200">Include Latest Gateway Window</div>
                <div className="font-mono text-[10px] text-slate-400">
                  {activeWindow
                    ? `${activeWindow.window_id} · ${activeWindow.inference.alert}`
                    : 'No window streamed yet'}
                </div>
              </div>
              <input
                type="checkbox"
                checked={attachWindow}
                onChange={(e) => setAttachWindow(e.target.checked)}
                className="accent-blue-500 h-4 w-4"
              />
            </label>

            <div className="space-y-1.5">
              <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                Suggested Review Questions
              </div>
              {SUGGESTED_QUESTIONS.map((q) => (
                <button
                  key={q}
                  onClick={() => sendQuestion(q)}
                  disabled={loading}
                  className="w-full rounded border border-[#232838] bg-[#181c27] px-3 py-2 text-left text-xs text-slate-300 hover:border-blue-500/50 hover:text-white transition disabled:opacity-50"
                >
                  {q}
                </button>
              ))}
              {activeWindow && (
                <button
                  onClick={() =>
                    sendQuestion(
                      `Analyze window ${activeWindow.window_id} (${activeWindow.inference.alert}): why did Stage 1 and Stage 2 score it this way and should we block ${activeWindow.display_src_ip}?`
                    )
                  }
                  disabled={loading}
                  className="w-full rounded border border-violet-500/40 bg-violet-500/15 px-3 py-2 text-left text-xs font-medium text-violet-200 hover:bg-violet-500/25 transition disabled:opacity-50"
                >
                  Ask about active window {activeWindow.window_id} ({activeWindow.inference.alert})
                </button>
              )}
            </div>
          </div>
        </div>
      </div>

      {/* Right: Chat Panel */}
      <div className="lg:col-span-8 rounded-lg border border-[#232838] bg-[#13161f] overflow-hidden flex flex-col min-h-[540px] max-h-[680px]">
        <div className="border-b border-[#232838] bg-[#191d28] px-4 py-2.5 flex items-center justify-between">
          <div className="flex items-center gap-2">
            <Terminal className="h-4 w-4 text-blue-400" />
            <span className="text-xs font-semibold uppercase tracking-wider text-slate-200">
              Interactive Q&amp;A Console
            </span>
          </div>
          <span className="font-mono text-[11px] text-slate-400">Model: gemini-3.5-flash-lite</span>
        </div>

        <div className="flex-1 overflow-y-auto p-4 space-y-3">
          {messages.map((m, idx) => (
            <div
              key={idx}
              className={`flex gap-3 ${m.role === 'user' ? 'justify-end' : 'justify-start'}`}
            >
              {m.role === 'assistant' && (
                <div className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded border border-blue-500/40 bg-blue-500/15">
                  <Bot className="h-4 w-4 text-blue-300" />
                </div>
              )}
              <div
                className={`max-w-[85%] rounded-md border px-3.5 py-2.5 text-xs leading-relaxed whitespace-pre-wrap ${
                  m.role === 'user'
                    ? 'border-blue-500/40 bg-blue-600/20 text-slate-100'
                    : 'border-[#232838] bg-[#181c27] text-slate-200'
                }`}
              >
                {m.text}
                {(m.model || m.windowId) && (
                  <div className="mt-2 border-t border-[#232838] pt-1.5 font-mono text-[10px] text-slate-400 flex gap-3">
                    {m.model && <span>{m.model}</span>}
                    {m.windowId && <span>context: {m.windowId}</span>}
                  </div>
                )}
              </div>
              {m.role === 'user' && (
                <div className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded border border-[#2a3042] bg-[#181c27]">
                  <User className="h-4 w-4 text-slate-300" />
                </div>
              )}
            </div>
          ))}
          {loading && (
            <div className="flex items-center gap-2 text-xs text-slate-400 font-mono">
              <Bot className="h-4 w-4 text-blue-400 animate-pulse" />
              Analyzing telemetry with Gemini...
            </div>
          )}
          {error && (
            <div className="rounded border border-red-500/40 bg-red-500/10 p-2.5 text-xs text-red-300">
              {error}
            </div>
          )}
        </div>

        <form
          onSubmit={(e) => {
            e.preventDefault();
            sendQuestion(input);
          }}
          className="border-t border-[#232838] bg-[#191d28] p-3 flex gap-2"
        >
          <input
            type="text"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="Ask Gemini about Stage 1/2 cascade logic, LOAO results, or live alerts..."
            className="flex-1 rounded border border-[#2a3042] bg-[#13161f] px-3 py-2 text-xs text-white placeholder-slate-500 focus:outline-none focus:border-blue-500"
          />
          <button
            type="submit"
            disabled={loading || !input.trim()}
            className="inline-flex items-center gap-1.5 rounded bg-blue-600 px-4 py-2 text-xs font-medium text-white hover:bg-blue-500 disabled:opacity-50 transition"
          >
            <Send className="h-3.5 w-3.5" />
            Ask AI
          </button>
        </form>
      </div>
    </div>
  );
};
