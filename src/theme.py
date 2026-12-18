"""Look and feel: colour palettes for light and dark mode, and the CSS (including the motion) used by the app.

The page colours themselves come from .streamlit/config.toml ([theme.light] and [theme.dark]); this module styles the
extra parts (cards, banners, greeting) in the matching colours and adds the animations.
"""
from string import Template

PALETTES = {
    "light": dict(
        page="#ffffff", card="#ffffff", card_alt="#f6f8fb", border="#dfe3ea", heading="#0b2e59", text="#1f2937",
        muted="#5b6472", accent="#0b2e59", accent2="#2a78d6", nav_on="#e4eaf4", shadow="rgba(11,46,89,.12)",
        hero_a="#0b2e59", hero_b="#1d5fb4", hero_text="#ffffff",
        demo_bg="#fff7e6", demo_bd="#e08a00", demo_tx="#6b4300",
        upload_bg="#eaf2fd", upload_bd="#2a78d6", upload_tx="#0f3a73",
        real_bg="#e9f7ef", real_bd="#1b8a5a", real_tx="#0e4a31",
        model_bg="#f0f2f6", model_bd="#6b7280", model_tx="#374151"),
    "dark": dict(
        page="#0e1420", card="#161e2d", card_alt="#1b2538", border="#26324a", heading="#e3e8f0", text="#e3e8f0",
        muted="#9aa7bb", accent="#6fa8f0", accent2="#6fa8f0", nav_on="#22304a", shadow="rgba(0,0,0,.45)",
        hero_a="#12305c", hero_b="#1f5fae", hero_text="#ffffff",
        demo_bg="#2b2210", demo_bd="#e0a030", demo_tx="#f3d9a4",
        upload_bg="#112238", upload_bd="#4f95e6", upload_tx="#bcd8fa",
        real_bg="#102a1f", real_bd="#2fb07a", real_tx="#b7ecd2",
        model_bg="#1b2538", model_bd="#7c8aa3", model_tx="#d0d7e3"),
}

_CSS = Template("""<style>
:root{--ease:cubic-bezier(.2,.7,.2,1)}
@keyframes rise{from{opacity:0;transform:translateY(12px)}to{opacity:1;transform:none}}
@keyframes fade{from{opacity:0}to{opacity:1}}
@keyframes drift{0%{background-position:0% 50%}50%{background-position:100% 50%}100%{background-position:0% 50%}}
@keyframes wave{0%,60%,100%{transform:rotate(0)}10%,30%{transform:rotate(14deg)}20%,40%{transform:rotate(-8deg)}50%{transform:rotate(10deg)}}
@keyframes pulse{0%{box-shadow:0 0 0 0 rgba(46,176,122,.55)}70%{box-shadow:0 0 0 8px rgba(46,176,122,0)}100%{box-shadow:0 0 0 0 rgba(46,176,122,0)}}

.block-container{padding-top:2.4rem;padding-bottom:3rem;max-width:1400px}
h1{font-size:1.85rem!important;font-weight:700!important;color:$heading;letter-spacing:-.01em;margin-bottom:0!important;padding-bottom:.15rem!important}
h2,h3{color:$heading;font-weight:650!important}
h3{font-size:1.15rem!important}

/* page content rises in, one block after another */
[data-testid="stMain"] .block-container > [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"],
[data-testid="stMain"] .block-container > [data-testid="stVerticalBlock"] > [data-testid="stLayoutWrapper"]{animation:rise .5s var(--ease) both}
[data-testid="stMain"] .block-container > [data-testid="stVerticalBlock"] > :nth-child(2){animation-delay:.04s}
[data-testid="stMain"] .block-container > [data-testid="stVerticalBlock"] > :nth-child(3){animation-delay:.08s}
[data-testid="stMain"] .block-container > [data-testid="stVerticalBlock"] > :nth-child(4){animation-delay:.12s}
[data-testid="stMain"] .block-container > [data-testid="stVerticalBlock"] > :nth-child(5){animation-delay:.16s}
[data-testid="stMain"] .block-container > [data-testid="stVerticalBlock"] > :nth-child(6){animation-delay:.2s}
[data-testid="stMain"] .block-container > [data-testid="stVerticalBlock"] > :nth-child(n+7){animation-delay:.24s}

/* cards */
[data-testid="stMetric"]{background:$card;border-radius:12px;border-color:$border!important;
  transition:transform .25s var(--ease),box-shadow .25s var(--ease),border-color .25s}
[data-testid="stMetric"]:hover{transform:translateY(-3px);box-shadow:0 10px 24px $shadow;border-color:$accent2!important}
[data-testid="stMetricLabel"] p{font-size:.78rem;color:$muted;font-weight:650;text-transform:uppercase;letter-spacing:.05em}
[data-testid="stMetricValue"]{color:$heading;font-weight:700}
[data-testid="stColumn"]:nth-child(2) [data-testid="stMetric"]{animation:rise .5s .06s var(--ease) both}
[data-testid="stColumn"]:nth-child(3) [data-testid="stMetric"]{animation:rise .5s .12s var(--ease) both}
[data-testid="stColumn"]:nth-child(4) [data-testid="stMetric"]{animation:rise .5s .18s var(--ease) both}
[data-testid="stPlotlyChart"]{background:$card;border:1px solid $border;border-radius:12px;padding:.35rem .5rem;
  animation:fade .7s var(--ease) both;transition:box-shadow .25s var(--ease)}
[data-testid="stPlotlyChart"]:hover{box-shadow:0 8px 22px $shadow}
[data-testid="stDataFrame"]{border-radius:10px;overflow:hidden}
[data-testid="stExpander"] details{border-radius:10px;border-color:$border;transition:box-shadow .2s}
[data-testid="stExpander"] details:hover{box-shadow:0 4px 14px $shadow}
button[kind],[data-testid="stDownloadButton"] button{transition:transform .18s var(--ease),box-shadow .18s var(--ease)!important}
button[kind]:hover,[data-testid="stDownloadButton"] button:hover{transform:translateY(-1px);box-shadow:0 4px 12px $shadow}
button[kind]:active{transform:scale(.97)}
[data-baseweb="tab"]{transition:color .2s,background .2s}

/* sidebar */
[data-testid="stSidebar"]{border-right:1px solid $border}
[data-testid="stSidebar"] h1{font-size:1.15rem!important;line-height:1.25}
[data-testid="stSidebar"] [role="radiogroup"]{gap:.1rem}
[data-testid="stSidebar"] [role="radiogroup"] label{padding:.4rem .65rem;border-radius:9px;width:100%;
  transition:background .2s var(--ease),transform .2s var(--ease)}
[data-testid="stSidebar"] [role="radiogroup"] label:hover{background:$nav_on;transform:translateX(3px)}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked){background:$nav_on;font-weight:650;
  box-shadow:inset 3px 0 0 $accent2}
.brand{display:flex;align-items:center;gap:.7rem;margin:.2rem 0 .1rem 0;animation:fade .6s both}
.brand .mark{width:38px;height:38px;border-radius:11px;background:linear-gradient(135deg,$hero_a,$hero_b);
  display:grid;place-items:center;color:#fff;font-weight:800;font-size:1.05rem;letter-spacing:-.02em;
  box-shadow:0 6px 14px $shadow}
.brand .name{font-size:1.25rem;font-weight:750;color:$heading;line-height:1.1}
.brand .tag{font-size:.78rem;color:$muted;line-height:1.25}
.hello{margin:.6rem 0 .2rem 0;padding:.55rem .75rem;border-radius:10px;background:$card_alt;border:1px solid $border;
  font-size:.9rem;color:$text;animation:rise .5s .1s var(--ease) both}
.hello b{color:$heading}
.wave{display:inline-block;transform-origin:70% 70%;animation:wave 2.2s 1s 1 both}

/* greeting banner */
.hero{position:relative;overflow:hidden;border-radius:16px;padding:1.35rem 1.6rem;margin:.2rem 0 1rem 0;color:$hero_text;
  background:linear-gradient(120deg,$hero_a,$hero_b,$hero_a);background-size:220% 220%;animation:drift 14s ease infinite;
  box-shadow:0 12px 28px $shadow}
.hero:after{content:"";position:absolute;right:-60px;top:-70px;width:240px;height:240px;border-radius:50%;
  background:radial-gradient(circle,rgba(255,255,255,.22),rgba(255,255,255,0) 68%)}
.hero h2{color:$hero_text!important;margin:0 0 .15rem 0!important;font-size:1.55rem!important;font-weight:700!important}
.hero p{margin:0;opacity:.88;font-size:.98rem;max-width:60rem}
.hero .chips{display:flex;flex-wrap:wrap;gap:.45rem;margin-top:.8rem}
.hero .chip{background:rgba(255,255,255,.16);border:1px solid rgba(255,255,255,.28);padding:.18rem .65rem;border-radius:999px;
  font-size:.8rem;backdrop-filter:blur(4px);transition:background .2s}
.hero .chip:hover{background:rgba(255,255,255,.28)}
.hero .live{display:inline-block;width:8px;height:8px;border-radius:50%;background:#2fd08e;margin-right:.4rem;animation:pulse 2s infinite}

/* data-source banners */
.strip{padding:.55rem .95rem;border-radius:10px;font-size:.88rem;margin:.4rem 0 .8rem 0;border-left:4px solid;
  transition:transform .2s var(--ease)}
.strip:hover{transform:translateX(2px)}
.strip.demo{background:$demo_bg;border-color:$demo_bd;color:$demo_tx}
.strip.upload{background:$upload_bg;border-color:$upload_bd;color:$upload_tx}
.strip.real{background:$real_bg;border-color:$real_bd;color:$real_tx}
.strip.model{background:$model_bg;border-color:$model_bd;color:$model_tx}
.subtitle{color:$muted;margin:.1rem 0 .2rem 0;font-size:1rem}
@media (max-width:640px){.block-container{padding-left:1rem;padding-right:1rem}.hero{padding:1.05rem 1.1rem}.hero h2{font-size:1.25rem!important}}
@media (prefers-reduced-motion:reduce){*,*:before,*:after{animation:none!important;transition:none!important}}
</style>""")


def css(mode: str) -> str:
    return _CSS.substitute(PALETTES.get(mode, PALETTES["light"]))


def greeting(hour: int) -> str:
    return "Good morning" if hour < 12 else "Good afternoon" if hour < 17 else "Good evening"
