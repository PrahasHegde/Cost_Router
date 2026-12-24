import { useEffect, useRef, useState } from "react";
import type { Route, Stats } from "../api";
import { RouteTag } from "../components";
import { ROUTE_ORDER, ROUTES } from "../format";

const HEIGHT = 220;
const LEFT = 36;
const TOP = 12;
const BOTTOM = 26;
const PLOT = HEIGHT - TOP - BOTTOM;

type Day = Stats["daily"][number];
const total = (day: Day) => Object.values(day.routes).reduce((a, b) => a + b, 0);

/** A round step that covers the peak in at most four intervals. */
function gridStep(peak: number): number {
  const unit = 10 ** Math.floor(Math.log10(peak / 2));
  return Math.max(1, [1, 2, 5, 10].map((m) => m * unit).find((s) => s * 4 >= peak)!);
}

export function RequestsChart({ daily }: { daily: Day[] }) {
  const box = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(800);
  const [active, setActive] = useState<number | null>(null);

  useEffect(() => {
    const observer = new ResizeObserver(([entry]) => setWidth(Math.max(280, entry.contentRect.width)));
    observer.observe(box.current!);
    return () => observer.disconnect();
  }, []);

  const peak = Math.max(4, ...daily.map(total));
  const step = gridStep(peak);
  const max = Math.ceil(peak / step) * step;
  const y = (value: number) => TOP + PLOT * (1 - value / max);
  const band = (width - LEFT) / daily.length;
  const bar = Math.min(28, band * 0.6);
  const labelEvery = Math.ceil(56 / band);
  const day = active === null ? null : daily[active];

  return (
    <div>
      <div className="legend">
        {ROUTE_ORDER.map((route) => (
          <RouteTag key={route} route={route} />
        ))}
      </div>
      <div className="chart" ref={box} onPointerLeave={() => setActive(null)}>
        <svg width={width} height={HEIGHT} role="img" aria-label="Requests per day, split by route">
          {Array.from({ length: max / step + 1 }, (_, i) => i * step).map((value) => (
            <g key={value}>
              <line x1={LEFT} x2={width} y1={y(value)} y2={y(value)} />
              <text x={LEFT - 8} y={y(value) + 4} textAnchor="end">{value}</text>
            </g>
          ))}
          {daily.map((d, i) => {
            const x = LEFT + band * i + (band - bar) / 2;
            const parts = ROUTE_ORDER.filter((route) => d.routes[route]);
            let sum = 0;
            return (
              <g key={d.date}>
                {parts.map((route: Route, k) => {
                  const bottom = y(sum);
                  sum += d.routes[route]!;
                  const last = k === parts.length - 1;
                  const h = Math.max(1, bottom - y(sum) - (last ? 0 : 2)); // 2px gap between parts
                  const r = last ? Math.min(4, h) : 0;
                  return (
                    <path
                      key={route}
                      data-route={route}
                      d={`M${x} ${bottom}v${r - h}q0 ${-r} ${r} ${-r}h${bar - 2 * r}q${r} 0 ${r} ${r}v${h - r}z`}
                    />
                  );
                })}
                {(daily.length - 1 - i) % labelEvery === 0 && (
                  <text x={Math.min(x + bar / 2, width - 18)} y={HEIGHT - 6} textAnchor="middle">
                    {d.date.slice(5)}
                  </text>
                )}
                <rect
                  x={LEFT + band * i}
                  width={band}
                  height={HEIGHT - BOTTOM}
                  className={active === i ? "hover" : ""}
                  onPointerEnter={() => setActive(i)}
                />
              </g>
            );
          })}
        </svg>
        {day && (
          // Beside the bar, on the side with more room, so that it never covers it.
          <div
            className="tip"
            style={
              active! < daily.length / 2
                ? { left: LEFT + band * (active! + 1) + 6 }
                : { right: width - LEFT - band * active! + 6 }
            }
          >
            <strong>{day.date}</strong>
            {total(day) === 0 && <div>No requests</div>}
            {ROUTE_ORDER.filter((route) => day.routes[route]).map((route) => (
              <div key={route}>
                <span className="route" data-route={route}>{ROUTES[route]}</span> <b>{day.routes[route]}</b>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
