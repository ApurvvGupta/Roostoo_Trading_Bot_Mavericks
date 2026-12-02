import React from "react";

export function PageHeader({ title, description, actions }) {
  return (
    <header className="page-header">
      <div>
        <h1 className="page-title">{title}</h1>
        {description && <p className="page-description">{description}</p>}
      </div>
      {actions && <div className="header-actions">{actions}</div>}
    </header>
  );
}

export function KpiCard({ label, value, delta, deltaTone = "neutral" }) {
  const toneCls =
    deltaTone === "positive"
      ? "txt-positive"
      : deltaTone === "negative"
        ? "txt-negative"
        : "txt-muted";

  return (
    <div className="kpi-card">
      <span className="kpi-label">{label}</span>
      <strong className="kpi-value">{value}</strong>
      {delta && <span className={`kpi-delta ${toneCls}`}>{delta}</span>}
    </div>
  );
}

export function Card({ title, subtitle, action, children, className = "" }) {
  return (
    <section className={`card ${className}`.trim()}>
      {(title || action) && (
        <div className="card-header">
          <div>
            {title && <h2 className="card-title">{title}</h2>}
            {subtitle && <p className="card-subtitle">{subtitle}</p>}
          </div>
          {action && <div>{action}</div>}
        </div>
      )}
      {children}
    </section>
  );
}

export function StatusText({ label, tone = "neutral" }) {
  return (
    <span className={`status-indicator status-${tone}`}>
      <span className="status-dot" aria-hidden="true" />
      <span>{label}</span>
    </span>
  );
}

export function SignalStatus({ signal }) {
  const s = (signal || "HOLD").toUpperCase();
  const tone = s === "BUY" ? "success" : s === "SELL" ? "error" : "warning";
  return <StatusText label={s} tone={tone} />;
}

export function formatCurrency(value, digits = 2) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return "--";
  return `$${Number(value).toLocaleString("en-US", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  })}`;
}

export function formatPrice(value) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return "--";
  const num = Number(value);
  if (num >= 1000) {
    return `$${num.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
  }
  if (num >= 1) return `$${num.toFixed(3)}`;
  return `$${num.toFixed(6)}`;
}
