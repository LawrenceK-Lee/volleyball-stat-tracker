"""Stats from events + rallies, the HTML report, and the annotated video.

Everything here works from events.csv / rallies.csv alone, so hand-corrected CSVs can be
re-stat'ed with `vst restat`.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from jinja2 import Template

from vst import court
from vst.identity import player_name
from vst.rally import ATTACK, BLOCK, DIG, DUMP, EXTRA, FREE_BALL, FREE_BALL_PASS, RECEPTION, SERVE, SET

PLAYER_COLUMNS = [
    "serves", "aces", "serve_errors", "receptions", "digs", "free_ball_passes", "sets",
    "attacks", "hits", "tips", "dumps", "kills", "attack_errors", "free_balls_sent",
    "blocks", "block_kills",
]


def _truthy(v) -> bool:
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "yes")
    return bool(v) and not (isinstance(v, float) and np.isnan(v))


def compute_stats(events: pd.DataFrame, rallies: pd.DataFrame, roster: dict[int, str]) -> dict:
    per = defaultdict(lambda: dict.fromkeys(PLAYER_COLUMNS, 0))
    side_of_player: dict[str, str] = {}

    def key(row) -> str:
        name = player_name(row.player, row.side, roster)
        side_of_player[name] = row.side
        return name

    team = {s: {"points": 0, "rallies_served": 0, "sideouts": 0, "receptions": 0} for s in (court.NEAR, court.FAR)}
    counted = rallies[~rallies.replayed.map(_truthy)] if len(rallies) else rallies

    for e in events.itertuples(index=False):
        k = key(e)
        p = per[k]
        if e.type == SERVE:
            p["serves"] += 1
        elif e.type == RECEPTION:
            p["receptions"] += 1
        elif e.type == DIG:
            p["digs"] += 1
        elif e.type == FREE_BALL_PASS:
            p["free_ball_passes"] += 1
        elif e.type == SET:
            p["sets"] += 1
        elif e.type == ATTACK:
            p["attacks"] += 1
            sub = e.subtype if isinstance(e.subtype, str) else ""
            p["dumps" if sub == DUMP else "tips" if sub == "tip" else "hits"] += 1
        elif e.type == FREE_BALL:
            p["free_balls_sent"] += 1
        elif e.type == BLOCK:
            p["blocks"] += 1

    rally_lengths = []
    for r in counted.itertuples(index=False):
        ev = events[(events.rally == r.rally)]
        if len(ev) == 0:
            continue
        rally_lengths.append(int((ev.type != SERVE).sum()))
        winner = r.winner if isinstance(r.winner, str) and r.winner in team else None
        if r.serve_side in team:
            team[r.serve_side]["rallies_served"] += 1
        if winner is None:
            continue
        team[winner]["points"] += 1
        if r.serve_side in team and winner != r.serve_side:
            team[winner]["sideouts"] += 1
        last = ev.iloc[-1]
        lk = key(last)
        if last.type == ATTACK:
            per[lk]["kills" if last.side == winner else "attack_errors"] += 1
        elif last.type == BLOCK and last.side == winner:
            per[lk]["block_kills"] += 1
        serve = ev[ev.type == SERVE]
        if len(serve):
            s = serve.iloc[0]
            sk = key(s)
            others = ev[(ev.type != SERVE)]
            receiving = others[others.side != s.side]
            if winner == s.side and len(receiving) <= 1 and (others.side == s.side).sum() == 0:
                per[sk]["aces"] += 1
            if winner != s.side and len(others) == 0:
                per[sk]["serve_errors"] += 1

    players = [
        {"name": k, "side": side_of_player.get(k, ""), **v}
        for k, v in sorted(per.items(), key=lambda kv: (side_of_player.get(kv[0], ""), kv[0]))
    ]
    return {
        "teams": team,
        "players": players,
        "rallies": {
            "total": int(len(rallies)),
            "counted": int(len(counted)),
            "replayed": int(len(rallies) - len(counted)),
            "unknown_winner": int(counted.winner.isna().sum()) if len(counted) else 0,
            "mean_touches": float(np.mean(rally_lengths)) if rally_lengths else 0.0,
        },
        "flags": int(events.flag.fillna("").astype(str).str.len().gt(0).sum()) if len(events) else 0,
    }


REPORT_HTML = Template("""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>{{ title }}</title>
<style>
 body{font:14px/1.45 system-ui,sans-serif;margin:24px;color:#1d1d1f;background:#fafafa}
 h1{font-size:22px;margin:0 0 4px} h2{font-size:16px;margin:28px 0 8px}
 .muted{color:#6e6e73} table{border-collapse:collapse;background:#fff;font-variant-numeric:tabular-nums}
 th,td{padding:4px 10px;border-bottom:1px solid #e5e5ea;text-align:right} th{background:#f2f2f7;position:sticky;top:0}
 td:first-child,th:first-child,td.l{text-align:left} .near{color:#0a64c8} .far{color:#c8410a}
 .flag{background:#fff4d6} .kpi{display:inline-block;margin-right:28px} .kpi b{font-size:22px;display:block}
</style></head><body>
<h1>{{ title }}</h1><div class="muted">{{ subtitle }}</div>
<h2>Score</h2>
{% for s, t in stats.teams.items() %}<div class="kpi {{ s }}"><b>{{ t.points }}</b>{{ s }} team · {{ t.sideouts }} side-outs</div>{% endfor %}
<div class="kpi"><b>{{ stats.rallies.counted }}</b>rallies ({{ stats.rallies.replayed }} replayed, {{ stats.rallies.unknown_winner }} unknown winner)</div>
<div class="kpi"><b>{{ '%.1f'|format(stats.rallies.mean_touches) }}</b>touches per rally</div>
<h2>Players</h2>
<table><tr><th>Player</th>{% for c in cols %}<th>{{ c.replace('_',' ') }}</th>{% endfor %}</tr>
{% for p in stats.players %}<tr><td class="{{ p.side }}">{{ p.name }}</td>{% for c in cols %}<td>{{ p[c] or '' }}</td>{% endfor %}</tr>{% endfor %}
</table>
<h2>Rallies</h2>
<table><tr><th>#</th><th>time</th><th>served by</th><th>winner</th><th class="l">reason</th><th class="l">sequence</th><th class="l">review</th></tr>
{% for r in rallies %}<tr class="{{ 'flag' if r.review else '' }}"><td>{{ r.rally }}</td><td>{{ r.time }}</td>
<td class="{{ r.serve_side }}">{{ r.serve_side }}</td><td class="{{ r.winner }}">{{ r.winner or '?' }}</td>
<td class="l">{{ r.reason }}</td><td class="l">{{ r.sequence }}</td><td class="l">{{ r.review }}</td></tr>{% endfor %}
</table>
<p class="muted">Edit events.csv / rallies.csv in the output folder and run <code>vst restat</code> to recompute.</p>
</body></html>""")


def _fmt_time(s: float) -> str:
    return f"{int(s // 60)}:{int(s % 60):02d}"


def write_report(out_dir: Path, events: pd.DataFrame, rallies: pd.DataFrame, roster: dict[int, str],
                 title: str) -> dict:
    stats = compute_stats(events, rallies, roster)
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2))
    rows = []
    for r in rallies.itertuples(index=False):
        ev = events[events.rally == r.rally]
        seq = " → ".join(
            f"{e.type}{'/' + e.subtype if isinstance(e.subtype, str) and e.subtype else ''}"
            f"{'?' if _truthy(e.synthetic) else ''}" for e in ev.itertuples(index=False))
        review = [str(x) for x in (r.flags if isinstance(r.flags, str) else "").split(";") if x]
        review += [f"{e.type}: {e.flag}" for e in ev.itertuples(index=False) if isinstance(e.flag, str) and e.flag]
        rows.append({
            "rally": r.rally, "time": _fmt_time(r.start_s), "serve_side": r.serve_side,
            "winner": r.winner if isinstance(r.winner, str) else None,
            "reason": ("REPLAYED · " if _truthy(r.replayed) else "") + (r.reason if isinstance(r.reason, str) else ""),
            "sequence": seq, "review": "; ".join(review),
        })
    html = REPORT_HTML.render(title=title, subtitle=f"{len(rallies)} rallies · generated by vst",
                              stats=stats, cols=PLAYER_COLUMNS, rallies=rows)
    (out_dir / "report.html").write_text(html, encoding="utf-8")
    return stats


# ---- annotated video ---------------------------------------------------------------------

SIDE_COLOR = {court.NEAR: (200, 100, 10), court.FAR: (10, 65, 200)}  # BGR


def write_annotated_video(video: str, out_path: Path, players: pd.DataFrame, ball: pd.DataFrame,
                          events: pd.DataFrame, rallies: pd.DataFrame, roster: dict[int, str],
                          fps: float, progress=None) -> None:
    cap = cv2.VideoCapture(str(video))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    vw = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    by_frame = {f: g for f, g in players.groupby("frame")}
    bx = ball["x"].to_numpy()
    by = ball["y"].to_numpy()
    hold = int(1.0 * fps)
    ev_by_frame = defaultdict(list)
    for e in events.itertuples(index=False):
        for f in range(int(e.frame), int(e.frame) + hold):
            ev_by_frame[f].append(e)
    score = {court.NEAR: 0, court.FAR: 0}
    rally_end = {int(r.end): r for r in rallies.itertuples(index=False)}
    rally_at = {}
    for r in rallies.itertuples(index=False):
        for f in range(int(r.start), int(r.end) + 1):
            rally_at[f] = int(r.rally)
    f = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        g = by_frame.get(f)
        if g is not None:
            for p in g.itertuples(index=False):
                side = court.side_of(p.court_y)
                c = SIDE_COLOR[side]
                cv2.rectangle(img, (int(p.x1), int(p.y1)), (int(p.x2), int(p.y2)), c, 2)
                cv2.putText(img, player_name(p.track_id, side, roster).split(" (")[0],
                            (int(p.x1), int(p.y1) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1)
        for k in range(max(0, f - 12), f + 1):
            if k < len(bx) and not np.isnan(bx[k]):
                cv2.circle(img, (int(bx[k]), int(by[k])), 3 if k < f else 7, (0, 255, 255), -1)
        for i, e in enumerate(ev_by_frame.get(f, [])):
            label = e.type + (f"/{e.subtype}" if isinstance(e.subtype, str) and e.subtype else "")
            label += f"  {player_name(e.player, e.side, roster)}"
            cv2.putText(img, label, (20, 90 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
            cv2.putText(img, label, (20, 90 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.8, SIDE_COLOR.get(e.side, (255, 255, 255)), 2)
        if f in rally_end:
            r = rally_end[f]
            if isinstance(r.winner, str) and r.winner in score and not _truthy(r.replayed):
                score[r.winner] += 1
        head = f"near {score[court.NEAR]} - {score[court.FAR]} far"
        if f in rally_at:
            head += f"   rally {rally_at[f]}"
        cv2.rectangle(img, (0, 0), (w, 44), (0, 0, 0), -1)
        cv2.putText(img, head, (20, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        vw.write(img)
        f += 1
        if progress and f % 500 == 0:
            progress(f)
    cap.release()
    vw.release()
