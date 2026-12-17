import { useEffect, useRef, useState } from "react";
import { ChevronDown } from "lucide-react";
import { fetchSystemStatus } from "../services/api";
import type { SystemStatus as Status } from "../types/query";

export default function SystemStatus() {
  const [status, setStatus] = useState<Status | null>(null);
  const [lastChecked, setLastChecked] = useState<Date>();
  const container = useRef<HTMLDetailsElement>(null);

  useEffect(() => {
    let stopped = false;
    let timer: number;
    async function check() {
      const next = await fetchSystemStatus().catch(() => null);
      if (stopped) return;
      setStatus(next);
      setLastChecked(new Date());
      timer = window.setTimeout(check, 10000);
    }
    void check();
    function dismiss(event: Event) {
      if (container.current && !container.current.contains(event.target as Node)) container.current.open = false;
    }
    document.addEventListener("pointerdown", dismiss);
    return () => {
      stopped = true;
      clearTimeout(timer);
      document.removeEventListener("pointerdown", dismiss);
    };
  }, []);

  const online = status?.health.status === "ok" && ["ok", "ready"].includes(status.ready.status);
  const state = !lastChecked ? "Checking" : online ? "System online" : status ? "Degraded" : "Offline";
  return (
    <details className="system" ref={container} onKeyDown={e => {
      if (e.key === "Escape") e.currentTarget.open = false;
    }}>
      <summary><span className={`dot ${online ? "ok" : lastChecked ? "off" : ""}`} />{state}<ChevronDown size={14} /></summary>
      <div className="system-popover">
        <p>API <strong>{status?.health.status ?? "Unavailable"}</strong></p>
        <p>Database <strong>{status?.ready.database ?? "Unavailable"}</strong></p>
        {lastChecked && <small>Last checked at {lastChecked.toLocaleTimeString()}</small>}
      </div>
    </details>
  );
}
