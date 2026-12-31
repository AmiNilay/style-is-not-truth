"""Builds the app's HTML. Everything from users, the LLM or the web is escaped here."""
import re
from html import escape

UNSURE_BELOW = 0.70

CSS = """<style>
:root { --ink:#14181B; --muted:#55616A; --rule:#BCC5C8; --paper:#FFFFFF;
  --real:#1D4E89; --real-bg:#D3E3F5; --fake:#8A4B00; --fake-bg:#FFE0B0;
  --yes:#1B6640; --no:#B3261E; --open:#55616A;
  --serif:Newsreader, Georgia, serif; }
[data-testid="stMainBlockContainer"] { max-width:1080px; padding:4.5rem 1.5rem 4rem; }
[data-testid="stHeader"] { background:transparent; }
.v h1, .v h2, .v h3, .v p { margin:0; padding:0; font-family:inherit; color:var(--ink); }
.v { color:var(--ink); line-height:1.5; }
.v a { color:var(--real); text-underline-offset:3px; }
.v a:focus-visible { outline:2px solid var(--ink); outline-offset:2px; }

.mast h1 { font-size:clamp(2.5rem, 7vw, 4.75rem); font-weight:800; line-height:.98;
  letter-spacing:-.035em; text-wrap:balance; }
.mast p { margin-top:1rem; font-size:1.125rem; max-width:44rem; color:var(--muted); text-wrap:pretty; }

[data-testid="stTextArea"] textarea { font-family:var(--serif); font-size:1.1875rem; line-height:1.5; }

.sum { border-top:3px solid var(--ink); padding-top:1.25rem; margin-top:1rem; }
.sum h2 { font-size:clamp(1.5rem, 3.6vw, 2.25rem); font-weight:700; line-height:1.15;
  letter-spacing:-.02em; text-wrap:balance; }
.sum h2 span { color:var(--muted); display:block; }

.col h3 { font-size:1.125rem; font-weight:700; }
.col .note { color:var(--muted); font-size:.9375rem; margin:.125rem 0 1.25rem; }

.scale { margin:0 0 1.5rem; }
.scale .name { font-size:.9375rem; display:flex; justify-content:space-between; gap:1rem; }
.scale .name b { font-weight:600; text-align:right; }
.track { position:relative; height:10px; margin:.625rem 0 .375rem; border-radius:5px;
  background:linear-gradient(90deg, var(--fake-bg) 30%, #DDE2E3 30% 70%, var(--real-bg) 70%); }
.track i { position:absolute; top:-4px; width:4px; height:18px; margin-left:-2px;
  background:var(--ink); border-radius:2px; }
.ends { display:flex; justify-content:space-between; font-size:.8125rem; color:var(--muted); }

.story { background:var(--paper); border:1px solid var(--rule); border-radius:3px;
  padding:1.125rem 1.25rem; font-family:var(--serif); font-size:1.125rem; line-height:1.65;
  white-space:pre-line; overflow-wrap:anywhere; max-height:24rem; overflow-y:auto; }
.v mark { color:var(--ink); padding:.05em .15em; border-radius:2px; }
.v mark.real { background:var(--real-bg); border-bottom:2px solid var(--real); }
.v mark.fake { background:var(--fake-bg); border-bottom:2px dotted var(--fake); }
.key { margin-top:.75rem !important; font-size:.875rem; color:var(--muted) !important; }

.claim { border-top:1px solid var(--rule); padding:1rem 0 1.25rem; }
.claim .verdict { font-weight:700; font-size:.9375rem; }
.claim.yes .verdict { color:var(--yes); } .claim.no .verdict { color:var(--no); }
.claim.open .verdict { color:var(--open); }
.claim .said { font-size:1.0625rem; font-weight:500; margin-top:.125rem; }
.claim blockquote { margin:.75rem 0 .5rem; padding:0 0 0 1rem; border-left:2px solid var(--rule);
  font-family:var(--serif); font-size:1.0625rem; overflow-wrap:anywhere; }
.claim .why { color:var(--muted); font-size:.9375rem; margin-top:.375rem; }
.claim .src { font-size:.9375rem; }

.how { border-top:3px solid var(--ink); margin-top:4rem; padding-top:1.5rem; }
.how h2 { font-size:1.75rem; font-weight:700; letter-spacing:-.02em; line-height:1.15; }
.how ol { list-style:none; margin:1.5rem 0 0; padding:0; display:grid; gap:1.5rem 2rem;
  grid-template-columns:repeat(auto-fit, minmax(13rem, 1fr)); }
.how li { margin:0; padding:.875rem 0 0; border-top:1px solid var(--rule); font-size:1rem; }
.how li b { display:block; font-weight:700; margin-bottom:.25rem; }
.how li p { color:var(--muted); }

.find { border-top:3px solid var(--ink); margin-top:4rem; padding-top:1.5rem; }
.find h2 { font-size:1.75rem; font-weight:700; letter-spacing:-.02em; line-height:1.15;
  text-wrap:balance; max-width:34rem; }
.find p { max-width:40rem; margin-top:.75rem; text-wrap:pretty; }
.find .wrap { overflow-x:auto; margin-top:1.5rem; }
.find table { border-collapse:collapse; width:100%; font-variant-numeric:tabular-nums; }
.find th, .find td { text-align:right; padding:.75rem 0 .75rem 1.5rem; border:0;
  border-bottom:1px solid var(--rule); vertical-align:baseline; }
.find th:first-child, .find td:first-child { text-align:left; padding-left:0; }
.find thead th { font-size:.875rem; font-weight:500; color:var(--muted); }
.find tbody th { font-weight:500; }
.find td { font-size:1.375rem; font-weight:500; color:var(--muted); }
.find td.drop { color:var(--ink); font-weight:800; }
.find .foot { color:var(--muted); font-size:.9375rem; }
</style>"""

MASTHEAD = """<div class="v mast"><h1>Style is not truth</h1>
<p>Paste a news story. One AI judges how it sounds. Another checks its claims against the evidence.</p></div>"""


def style_label(p_real: float | None) -> str | None:
    if p_real is None:
        return None
    if max(p_real, 1 - p_real) < UNSURE_BELOW:
        return "unsure"
    return "real" if p_real >= 0.5 else "fake"


def summary(label: str | None, facts: list | None) -> str:
    """One line on how the story sounds, one on what the evidence says."""
    sound = {"real": "It sounds like real reporting.", "fake": "It sounds like fake news.",
             "unsure": "Its style gives no clear signal.",
             None: "It is too short to judge by style."}[label]
    if facts is None:
        evidence = "The facts were not checked."
    elif not facts:
        evidence = "It has no specific claim to check."
    else:
        total = len(facts)
        refuted = sum(f["verdict"] == "REFUTED" for f in facts)
        supported = sum(f["verdict"] == "SUPPORTED" for f in facts)
        claims = "claim" if total == 1 else "claims"
        if refuted:
            evidence = f"The evidence refutes {refuted} of {total} {claims}."
        elif supported:
            evidence = f"The evidence supports {supported} of {total} {claims}."
        else:
            evidence = "No evidence settles it either way."
    return f'<div class="v sum"><h2><span>{sound}</span>{evidence}</h2></div>'


def scale(name: str, p_real: float) -> str:
    words = {"real": "Sounds real", "fake": "Sounds fake", "unsure": "Not sure"}[style_label(p_real)]
    spot = min(max(p_real * 100, 1), 99)
    return (f'<div class="scale"><div class="name"><span>{escape(name)}</span><b>{words}</b></div>'
            f'<div class="track"><i style="left:{spot:.0f}%"></i></div>'
            '<div class="ends"><span>Fake news</span><span>Real reporting</span></div></div>')


def highlight(article: str, pulls: dict[str, float], limit: int = 16) -> str:
    """Mark the words that pulled the model hardest, in either direction."""
    top = dict(sorted(pulls.items(), key=lambda p: -abs(p[1]))[:limit])
    parts, last = [], 0
    for match in re.finditer(r"\b\w\w+\b", article):
        pull = top.get(match.group().lower())
        if pull:
            side = "real" if pull > 0 else "fake"
            parts.append(escape(article[last:match.start()]))
            parts.append(f'<mark class="{side}">{escape(match.group())}</mark>')
            last = match.end()
    parts.append(escape(article[last:]))
    return "".join(parts)


def style_column(models: list[tuple[str, float]], article: str, pulls: dict[str, float]) -> str:
    head = ('<div class="v col"><h3>How it sounds</h3><p class="note">Judged by a model I trained, on wording '
            'alone. On unfamiliar news it is right only about half the time.</p>')
    if not models:
        return head + "<p>Paste at least 30 words to judge the style.</p></div>"
    return (head + "".join(scale(name, p) for name, p in models)
            + f'<div class="story">{highlight(article, pulls)}</div>'
            '<p class="key">Words that pulled the simple model toward '
            '<mark class="fake">fake</mark> or <mark class="real">real</mark>.</p></div>')


def evidence_head(ai: str) -> str:
    return (f'<div class="v col"><h3>What the evidence says</h3><p class="note">Claims picked and '
            f'judged by {ai}, using Wikipedia. Open the source before relying on it.</p></div>')


def step_label(ai: str, step: str, number: int, total: int) -> str:
    return {"read": f"{ai} is reading the story",
            "search": f"Searching Wikipedia for claim {number} of {total}",
            "judge": f"{ai} is judging claim {number} of {total}"}[step]


def how_it_works(ai: str) -> str:
    steps = [("My trained model", "Judges the writing style and highlights the words that swayed it."),
             (ai, "Reads the story and picks out up to three claims."),
             ("Wikipedia search", "Finds pages about each claim. No AI in this step."),
             (ai, "Judges each claim using only those pages. Its quote must really be in the source.")]
    items = "".join(f"<li><b>{who}</b><p>{what}</p></li>" for who, what in steps)
    return f'<div class="v how"><h2>How the AI works</h2><ol>{items}</ol></div>'


def claim(item: dict) -> str:
    css, word = {"SUPPORTED": ("yes", "✓ Supported"), "REFUTED": ("no", "✕ Refuted")}.get(
        item["verdict"], ("open", "? Not enough evidence"))
    source = item["source"]
    if source:
        link = escape(source["title"])
        if re.match(r"https?://", source["url"]):
            link = (f'<a href="{escape(source["url"], quote=True)}" target="_blank" '
                    f'rel="noopener noreferrer">{link}</a>')
        detail = (f'<blockquote>{escape(item["quote"])}</blockquote>'
                  f'<p class="src">Source: {link}</p>')
    else:
        detail = f'<p class="why">{escape(item["reason"])}</p>'
    return (f'<div class="claim {css}"><p class="verdict">{word}</p>'
            f'<p class="said">{escape(item["claim"])}</p>{detail}</div>')


def claims(facts: list, ai: str) -> str:
    if not facts:
        return (f'<div class="v"><p>{ai} read this story and found no specific claim to check. '
                'Claims need details, such as a name, a place or a number.</p></div>')
    return '<div class="v">' + "".join(claim(f) for f in facts) + "</div>"


def finding(baseline: dict, bert: dict) -> str:
    rows = [("Simple model (TF-IDF)", baseline["after_cleaning"]), ("DistilBERT", bert)]
    body = "".join(
        f'<tr><th scope="row">{name}</th><td>{r["test"]["accuracy"]:.1%}</td>'
        f'<td class="drop">{r["external"]["accuracy"]:.1%}</td></tr>' for name, r in rows)
    return f"""<div class="v find"><h2>Why check twice? Because the classifiers failed.</h2>
<p>I trained two models to spot fake news. Both looked excellent, until they met news
collected by someone else. They had learned how certain sources write, not what is true.</p>
<div class="wrap"><table><thead><tr><th scope="col">Correct answers</th>
<th scope="col">Familiar sources</th><th scope="col">New sources</th></tr></thead>
<tbody>{body}</tbody></table></div>
<p class="foot">Guessing scores about 50%. Trained on English US political news from around
2016 to 2017. <a href="https://github.com/AmiNilay/style-is-not-truth" target="_blank"
rel="noopener noreferrer">Code, method and limits on GitHub</a></p></div>"""
