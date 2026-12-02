import React from "react";
import {
  Activity,
  BarChart2,
  Briefcase,
  FlaskConical,
  LayoutDashboard,
  Link2,
  SlidersHorizontal,
  X,
} from "lucide-react";
import { StatusText } from "./ui";

const NAV_GROUPS = [
  {
    heading: "Core",
    items: [
      { id: "overview", label: "Overview", icon: LayoutDashboard },
      { id: "markets", label: "Markets & Charts", icon: BarChart2 },
    ],
  },
  {
    heading: "Operations",
    items: [
      { id: "executions", label: "Positions & Executions", icon: Briefcase },
      { id: "strategy", label: "Strategy & Risk", icon: SlidersHorizontal },
      { id: "backtest", label: "Backtesting Lab", icon: FlaskConical },
    ],
  },
  {
    heading: "System",
    items: [{ id: "connections", label: "Connections & API", icon: Link2 }],
  },
];

export function Sidebar({ activePage, onNavigate, health, mobileOpen, onCloseMobile }) {
  const autoRunning = Boolean(health?.auto_running);
  const feedName = health?.last_provider_used || health?.provider || "binance";

  return (
    <>
      <div
        className={`sidebar-overlay ${mobileOpen ? "open" : ""}`}
        onClick={onCloseMobile}
        aria-hidden="true"
      />
      <aside className={`sidebar ${mobileOpen ? "open" : ""}`} aria-label="Primary navigation">
        <div>
          <div className="sidebar-brand">
            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
              <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
                <Activity size={17} color="#2563EB" strokeWidth={2} />
                <span className="brand-title">Mavericks Trading</span>
              </div>
              <button
                type="button"
                className="btn btn-secondary btn-sm mobile-close-btn"
                onClick={onCloseMobile}
                aria-label="Close navigation"
                style={{ display: mobileOpen ? "inline-flex" : "none" }}
              >
                <X size={14} />
              </button>
            </div>
            <div className="brand-meta">Algorithmic Execution v2.0</div>
          </div>

          <nav className="nav-groups">
            {NAV_GROUPS.map((group) => (
              <div key={group.heading}>
                <div className="nav-group-label">{group.heading}</div>
                <div className="nav-list">
                  {group.items.map((item) => {
                    const Icon = item.icon;
                    const isActive = activePage === item.id;
                    return (
                      <button
                        key={item.id}
                        type="button"
                        className={`nav-item ${isActive ? "active" : ""}`}
                        onClick={() => {
                          onNavigate(item.id);
                          onCloseMobile();
                        }}
                        aria-current={isActive ? "page" : undefined}
                      >
                        <Icon size={16} strokeWidth={1.8} />
                        <span>{item.label}</span>
                      </button>
                    );
                  })}
                </div>
              </div>
            ))}
          </nav>
        </div>

        <div className="sidebar-footer">
          <div className="sidebar-footer-row">
            <span>Scheduler</span>
            <StatusText
              label={autoRunning ? "Running" : "Manual"}
              tone={autoRunning ? "success" : "neutral"}
            />
          </div>
          <div className="sidebar-footer-row">
            <span>Market Feed</span>
            <span style={{ color: "var(--text-primary)", fontWeight: 500, textTransform: "capitalize" }}>
              {feedName}
            </span>
          </div>
          <div className="sidebar-footer-row">
            <span>Execution</span>
            <span style={{ color: "var(--text-primary)", fontWeight: 500, textTransform: "uppercase" }}>
              {health?.execution_mode || "paper"}
            </span>
          </div>
        </div>
      </aside>
    </>
  );
}
