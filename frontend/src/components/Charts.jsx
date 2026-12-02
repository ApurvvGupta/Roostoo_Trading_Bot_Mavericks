import React, { useMemo, useState } from "react";
import { formatPrice } from "./ui";

function formatShortTime(ts) {
  if (!ts) return "";
  const d = new Date(ts);
  if (Number.isNaN(d.getTime())) return "";
  return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}

export function PriceAnalysisChart({ candles = [], symbol }) {
  const [hoverIdx, setHoverIdx] = useState(null);

  const layout = useMemo(() => {
    if (!candles.length) return null;
    const width = 760;
    const height = 290;
    const pad = { top: 16, right: 72, bottom: 28, left: 12 };
    const innerW = width - pad.left - pad.right;
    const innerH = height - pad.top - pad.bottom;

    const highs = candles.map((c) => c.high);
    const lows = candles.map((c) => c.low);
    const maVals = candles.flatMap((c) => [c.ma5, c.ma15].filter((v) => v !== null && v !== undefined));
    const maxVal = Math.max(...highs, ...maVals);
    const minVal = Math.min(...lows, ...maVals);
    const span = maxVal - minVal || maxVal * 0.01 || 1;
    const yMin = minVal - span * 0.08;
    const yMax = maxVal + span * 0.08;

    const xFor = (i) => pad.left + ((i + 0.5) / candles.length) * innerW;
    const yFor = (v) => pad.top + ((yMax - v) / (yMax - yMin)) * innerH;
    const candleW = Math.max(4, Math.min(11, (innerW / candles.length) * 0.58));

    const buildLine = (key) => {
      const segments = [];
      let started = false;
      candles.forEach((c, idx) => {
        if (c[key] === null || c[key] === undefined) {
          started = false;
          return;
        }
        segments.push(`${started ? "L" : "M"}${xFor(idx).toFixed(1)},${yFor(c[key]).toFixed(1)}`);
        started = true;
      });
      return segments.join(" ");
    };

    const yTicks = [0, 0.25, 0.5, 0.75, 1].map((t) => {
      const val = yMin + t * (yMax - yMin);
      return { val, y: yFor(val) };
    });

    const xStep = Math.max(1, Math.floor(candles.length / 5));
    const xTicks = candles
      .map((c, i) => ({ label: formatShortTime(c.time), x: xFor(i), idx: i }))
      .filter((t) => t.idx % xStep === 0 || t.idx === candles.length - 1);

    return {
      width,
      height,
      pad,
      innerW,
      innerH,
      xFor,
      yFor,
      candleW,
      ma5Path: buildLine("ma5"),
      ma15Path: buildLine("ma15"),
      yTicks,
      xTicks,
    };
  }, [candles]);

  if (!layout) {
    return <div className="empty-state">No OHLCV candles available for {symbol}.</div>;
  }

  const active = hoverIdx !== null && candles[hoverIdx] ? candles[hoverIdx] : candles[candles.length - 1];

  return (
    <div>
      <div className="chart-meta-row">
        <div className="chart-readout-group">
          <span>O <strong>{formatPrice(active.open)}</strong></span>
          <span>H <strong>{formatPrice(active.high)}</strong></span>
          <span>L <strong>{formatPrice(active.low)}</strong></span>
          <span>C <strong>{formatPrice(active.close)}</strong></span>
          <span>RSI(14) <strong>{active.rsi14 ?? "--"}</strong></span>
        </div>
        <div className="chart-legend">
          <span className="legend-item">
            <span className="legend-swatch" style={{ backgroundColor: "#2563EB" }} />
            MA(5): <strong className="mono-num">{active.ma5 ? formatPrice(active.ma5) : "--"}</strong>
          </span>
          <span className="legend-item">
            <span className="legend-swatch" style={{ backgroundColor: "#D97706" }} />
            MA(15): <strong className="mono-num">{active.ma15 ? formatPrice(active.ma15) : "--"}</strong>
          </span>
        </div>
      </div>

      <svg
        viewBox={`0 0 ${layout.width} ${layout.height}`}
        className="chart-svg"
        onMouseLeave={() => setHoverIdx(null)}
        role="img"
        aria-label={`${symbol} price and moving average chart`}
      >
        {layout.yTicks.map((tick, idx) => (
          <g key={idx}>
            <line
              x1={layout.pad.left}
              x2={layout.width - layout.pad.right}
              y1={tick.y}
              y2={tick.y}
              stroke="#E2E8F0"
              strokeWidth="1"
            />
            <text
              x={layout.width - layout.pad.right + 8}
              y={tick.y + 4}
              fill="#64748B"
              fontSize="10.5"
              fontFamily="ui-monospace, SFMono-Regular, Menlo, monospace"
            >
              {formatPrice(tick.val)}
            </text>
          </g>
        ))}

        {layout.xTicks.map((t) => (
          <text
            key={t.idx}
            x={t.x}
            y={layout.height - 6}
            textAnchor="middle"
            fill="#64748B"
            fontSize="10"
            fontFamily="ui-monospace, SFMono-Regular, Menlo, monospace"
          >
            {t.label}
          </text>
        ))}

        {candles.map((c, idx) => {
          const x = layout.xFor(idx);
          const isUp = c.close >= c.open;
          const color = isUp ? "#16A34A" : "#DC2626";
          const yHigh = layout.yFor(c.high);
          const yLow = layout.yFor(c.low);
          const yTop = layout.yFor(Math.max(c.open, c.close));
          const yBot = layout.yFor(Math.min(c.open, c.close));
          const bodyH = Math.max(1.5, yBot - yTop);

          return (
            <g
              key={c.time}
              onMouseEnter={() => setHoverIdx(idx)}
              style={{ cursor: "crosshair" }}
            >
              <line x1={x} x2={x} y1={yHigh} y2={yLow} stroke={color} strokeWidth="1.1" />
              <rect
                x={x - layout.candleW / 2}
                y={yTop}
                width={layout.candleW}
                height={bodyH}
                fill={color}
                opacity={hoverIdx === idx ? 1 : 0.85}
                rx="1"
              />
              <rect
                x={x - layout.innerW / candles.length / 2}
                y={layout.pad.top}
                width={layout.innerW / candles.length}
                height={layout.innerH}
                fill="transparent"
              />
            </g>
          );
        })}

        {layout.ma5Path && (
          <path d={layout.ma5Path} fill="none" stroke="#2563EB" strokeWidth="1.75" />
        )}
        {layout.ma15Path && (
          <path d={layout.ma15Path} fill="none" stroke="#D97706" strokeWidth="1.75" />
        )}

        {hoverIdx !== null && (
          <line
            x1={layout.xFor(hoverIdx)}
            x2={layout.xFor(hoverIdx)}
            y1={layout.pad.top}
            y2={layout.height - layout.pad.bottom}
            stroke="#94A3B8"
            strokeDasharray="3 3"
          />
        )}
      </svg>
    </div>
  );
}

export function EquityCurveChart({ points = [], initialBalance = 50000 }) {
  const layout = useMemo(() => {
    if (!points.length) return null;
    const width = 640;
    const height = 220;
    const pad = { top: 16, right: 72, bottom: 26, left: 12 };
    const innerW = width - pad.left - pad.right;
    const innerH = height - pad.top - pad.bottom;

    const vals = points.map((p) => Number(p.equity));
    const maxVal = Math.max(...vals, initialBalance);
    const minVal = Math.min(...vals, initialBalance);
    const span = maxVal - minVal || 100;
    const yMin = minVal - span * 0.15;
    const yMax = maxVal + span * 0.15;

    const xFor = (i) =>
      points.length === 1 ? pad.left + innerW / 2 : pad.left + (i / (points.length - 1)) * innerW;
    const yFor = (v) => pad.top + ((yMax - v) / (yMax - yMin)) * innerH;

    const linePath = points
      .map((p, i) => `${i === 0 ? "M" : "L"}${xFor(i).toFixed(1)},${yFor(p.equity).toFixed(1)}`)
      .join(" ");

    const yTicks = [0, 0.5, 1].map((t) => {
      const val = yMin + t * (yMax - yMin);
      return { val, y: yFor(val) };
    });

    const firstTime = formatShortTime(points[0]?.timestamp);
    const lastTime = formatShortTime(points[points.length - 1]?.timestamp);

    return {
      width,
      height,
      pad,
      yBase: yFor(initialBalance),
      linePath,
      yTicks,
      firstTime,
      lastTime,
      xFor,
      yFor,
      lastVal: vals[vals.length - 1],
    };
  }, [points, initialBalance]);

  if (!layout) {
    return (
      <div className="empty-state">
        Run a cycle to begin recording portfolio equity snapshots.
      </div>
    );
  }

  return (
    <svg
      viewBox={`0 0 ${layout.width} ${layout.height}`}
      className="chart-svg"
      role="img"
      aria-label="Portfolio equity curve"
    >
      {layout.yTicks.map((tick, idx) => (
        <g key={idx}>
          <line
            x1={layout.pad.left}
            x2={layout.width - layout.pad.right}
            y1={tick.y}
            y2={tick.y}
            stroke="#E2E8F0"
            strokeWidth="1"
          />
          <text
            x={layout.width - layout.pad.right + 8}
            y={tick.y + 4}
            fill="#64748B"
            fontSize="10.5"
            fontFamily="ui-monospace, SFMono-Regular, Menlo, monospace"
          >
            ${Math.round(tick.val).toLocaleString("en-US")}
          </text>
        </g>
      ))}

      <line
        x1={layout.pad.left}
        x2={layout.width - layout.pad.right}
        y1={layout.yBase}
        y2={layout.yBase}
        stroke="#94A3B8"
        strokeDasharray="4 4"
      />

      {points.length > 1 ? (
        <path d={layout.linePath} fill="none" stroke="#2563EB" strokeWidth="2" />
      ) : (
        <circle cx={layout.xFor(0)} cy={layout.yFor(layout.lastVal)} r="4" fill="#2563EB" />
      )}

      {layout.firstTime && (
        <text
          x={layout.pad.left}
          y={layout.height - 6}
          fill="#64748B"
          fontSize="10"
          fontFamily="ui-monospace, SFMono-Regular, Menlo, monospace"
        >
          {layout.firstTime}
        </text>
      )}
      {layout.lastTime && points.length > 1 && (
        <text
          x={layout.width - layout.pad.right}
          y={layout.height - 6}
          textAnchor="end"
          fill="#64748B"
          fontSize="10"
          fontFamily="ui-monospace, SFMono-Regular, Menlo, monospace"
        >
          {layout.lastTime}
        </text>
      )}
    </svg>
  );
}

export function BacktestComparisonChart({
  points = [],
  initialBalance = 100000,
  splitIndex = null,
}) {
  const layout = useMemo(() => {
    if (!points.length) return null;
    const width = 760;
    const height = 270;
    const pad = { top: 20, right: 76, bottom: 28, left: 12 };
    const innerW = width - pad.left - pad.right;
    const innerH = height - pad.top - pad.bottom;

    const eqs = points.map((p) => Number(p.equity));
    const bench = points.map((p) => Number(p.benchmark_equity));
    const maxVal = Math.max(...eqs, ...bench, initialBalance);
    const minVal = Math.min(...eqs, ...bench, initialBalance);
    const span = maxVal - minVal || 100;
    const yMin = minVal - span * 0.1;
    const yMax = maxVal + span * 0.1;

    const xFor = (i) =>
      points.length === 1 ? pad.left + innerW / 2 : pad.left + (i / (points.length - 1)) * innerW;
    const yFor = (v) => pad.top + ((yMax - v) / (yMax - yMin)) * innerH;

    const strategyPath = points
      .map((p, i) => `${i === 0 ? "M" : "L"}${xFor(i).toFixed(1)},${yFor(p.equity).toFixed(1)}`)
      .join(" ");
    const benchmarkPath = points
      .map(
        (p, i) =>
          `${i === 0 ? "M" : "L"}${xFor(i).toFixed(1)},${yFor(p.benchmark_equity).toFixed(1)}`
      )
      .join(" ");

    const yTicks = [0, 0.25, 0.5, 0.75, 1].map((t) => {
      const val = yMin + t * (yMax - yMin);
      return { val, y: yFor(val) };
    });

    const splitX =
      splitIndex !== null && splitIndex > 0 && splitIndex < points.length
        ? xFor(splitIndex)
        : null;

    return {
      width,
      height,
      pad,
      strategyPath,
      benchmarkPath,
      yTicks,
      splitX,
      firstTime: formatShortTime(points[0]?.timestamp),
      lastTime: formatShortTime(points[points.length - 1]?.timestamp),
    };
  }, [points, initialBalance, splitIndex]);

  if (!layout) {
    return <div className="empty-state">Run a backtest to view equity vs. Buy &amp; Hold performance.</div>;
  }

  return (
    <div>
      <div className="chart-meta-row">
        <div className="chart-legend">
          <span className="legend-item">
            <span className="legend-swatch" style={{ backgroundColor: "#2563EB" }} />
            Strategy Equity
          </span>
          <span className="legend-item">
            <span
              className="legend-swatch"
              style={{ borderTop: "2px dashed #64748B", backgroundColor: "transparent" }}
            />
            Buy &amp; Hold Benchmark
          </span>
          {layout.splitX !== null && (
            <span className="legend-item">
              <span className="legend-swatch" style={{ backgroundColor: "#D97706" }} />
              Train | Out-of-Sample Split
            </span>
          )}
        </div>
        <span className="mono-num">
          {points.length} bars evaluated
        </span>
      </div>

      <svg
        viewBox={`0 0 ${layout.width} ${layout.height}`}
        className="chart-svg"
        role="img"
        aria-label="Backtest equity versus buy and hold benchmark"
      >
        {layout.yTicks.map((tick, idx) => (
          <g key={idx}>
            <line
              x1={layout.pad.left}
              x2={layout.width - layout.pad.right}
              y1={tick.y}
              y2={tick.y}
              stroke="#E2E8F0"
              strokeWidth="1"
            />
            <text
              x={layout.width - layout.pad.right + 8}
              y={tick.y + 4}
              fill="#64748B"
              fontSize="10.5"
              fontFamily="ui-monospace, SFMono-Regular, Menlo, monospace"
            >
              ${Math.round(tick.val).toLocaleString("en-US")}
            </text>
          </g>
        ))}

        {layout.splitX !== null && (
          <g>
            <line
              x1={layout.splitX}
              x2={layout.splitX}
              y1={layout.pad.top}
              y2={layout.height - layout.pad.bottom}
              stroke="#D97706"
              strokeDasharray="4 4"
              strokeWidth="1.5"
            />
            <text
              x={layout.splitX + 6}
              y={layout.pad.top + 10}
              fill="#D97706"
              fontSize="10"
              fontWeight="600"
            >
              OOS Test
            </text>
          </g>
        )}

        <path
          d={layout.benchmarkPath}
          fill="none"
          stroke="#64748B"
          strokeWidth="1.6"
          strokeDasharray="4 4"
        />
        <path d={layout.strategyPath} fill="none" stroke="#2563EB" strokeWidth="2.1" />

        {layout.firstTime && (
          <text
            x={layout.pad.left}
            y={layout.height - 6}
            fill="#64748B"
            fontSize="10"
            fontFamily="ui-monospace, SFMono-Regular, Menlo, monospace"
          >
            {layout.firstTime}
          </text>
        )}
        {layout.lastTime && (
          <text
            x={layout.width - layout.pad.right}
            y={layout.height - 6}
            textAnchor="end"
            fill="#64748B"
            fontSize="10"
            fontFamily="ui-monospace, SFMono-Regular, Menlo, monospace"
          >
            {layout.lastTime}
          </text>
        )}
      </svg>
    </div>
  );
}
