#!/usr/bin/env python3
"""Harvard President's Innovation Challenge deck for Cognisom.

Eleven slides of HTML printed to PDF with headless Chrome at 16:9. The
optional upload on the PIC form takes a pitch deck only. Machinery is
the PitchFest builder's; the content mirrors the submitted PIC answers,
so a judge who reads both finds the same numbers in both.

ACCURACY RULES (inherited from build_pitchfest_deck.py, plus TESLA):

  * TESLA 0.267 is NOT a leaderboard placement: the teams called their
    own variants, TESLA handed us the peptides. The comparator is 0.134
    (five teams scored on all six patients), never the pooled 0.137.
    The discriminating power is MHCflurry's, and the slide says so.
  * 37 of 608 is the POOLED positive rate (6.1%); 4.3% is the MEDIAN
    PER-PATIENT base rate. Each is labelled where it appears.
  * Two mechanisms, four tests, 1,109 tumours. Surviving pre-specified
    tests, never "validated". The null (p = 0.55) sits beside them.
  * SU2C TMB concordance is a round trip and appears nowhere.
  * No patent claim. No "agentic". Parameters are LABELLED by
    provenance, not "all sourced": 2 of 34 kinetic constants survived.
  * Priming / antigen presentation is NOT modelled, and the deck says so.
  * The market sized is biosimulation, the market we sell into.
  * No customer, revenue or funding number is invented.

Usage: python3 pitch/build_pic_deck.py [--pdf]
"""
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
OUT_HTML = HERE / "PIC_DECK.html"
OUT_PDF = HERE / "PIC_DECK.pdf"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

S = []


def li(items):
    return "<ul>" + "".join(f"<li>{x}</li>" for x in items) + "</ul>"


def card(title, body, accent=None):
    bar = f' style="border-top-color:{accent}"' if accent else ""
    return f'<div class="card"{bar}><h3>{title}</h3>{body}</div>'


def avatar():
    for ext in ("jpg", "jpeg", "png"):
        f = HERE / "img" / ("headshot." + ext)
        if f.exists():
            return f'<div class="avatar"><img src="img/{f.name}" alt="David Walker"></div>'
    return '<div class="avatar">DW</div>'


def slide(section, headline, body, footer=None, cls=""):
    n = len(S) + 1
    foot = f'<div class="foot">{footer}</div>' if footer else ""
    S.append(f'<section class="slide {cls}"><div class="eyebrow">'
             f'<span>{section}</span><span>Cognisom · {n:02d}</span></div>'
             f'<h2>{headline}</h2><div class="body">{body}</div>{foot}</section>')


def bar(label, value, scale, colour, note=""):
    w = 100.0 * value / scale
    return (f'<div class="bar"><div class="blabel">{label}</div>'
            f'<div class="btrack"><div class="bfill" style="width:{w:.1f}%;background:{colour}"></div>'
            f'<b style="color:{colour}">{value:.3f}</b></div>'
            f'<div class="bnote">{note}</div></div>')


# 1. Cover
S.append('''<section class="slide cover">
<div class="eyebrow"><span>Harvard President's Innovation Challenge · Health Care &amp; Life Sciences</span><span>Research use only</span></div>
<div class="cover-main">
 <div class="brand">Cognisom</div>
 <h1>A cancer vaccine is built for one patient.<br><em>The software that picks its targets should be too.</em></h1>
 <p class="lede">Cognisom takes one patient's own sequencing and simulates their tumour and immune system mechanistically, so every predicted target comes with named causes a scientist can inspect. Open source, with its failed tests published beside its passed ones.</p>
</div>
<div class="chips">
 <span class="chip">David Walker · Harvard Extension School · Harvard Innovation Labs member</span>
 <span class="chip">Eyentelligence, Inc.</span>
 <span class="chip">NVIDIA Inception member</span>
 <span class="chip">cognisom.com</span>
 <span class="chip">Apache 2.0</span>
</div>
</section>''')

# 2. Problem
slide("The problem",
  "Most predicted cancer-vaccine targets do nothing, and today's tools cannot say why.",
  f'''<div class="split">
 <div class="hero"><b>37 <small>of</small> 608</b>
  <span>peptides nominated by the field's leading prediction pipelines and then tested in patients' own T cells actually triggered an immune response. That is 6%.</span>
  <cite>TESLA consortium, Wells et al., Cell 2020</cite></div>
 <div class="stack">
  {card("A ranked list, with no reasons", "<p>Target predictors score how well a mutated peptide binds. They say nothing about the tumour it sits in: starved of oxygen, hiding its MHC-I, or already escaping.</p>", "#d9731f")}
  {card("So a failure teaches nothing", "<p>When a candidate fails, a score cannot tell you whether the target was wrong or the tumour was. Each iteration costs a patient-specific manufacturing run.</p>", "#d9731f")}
  {card("Who lives with this", "<p>Research teams designing cancer immunotherapies, in biotech companies and academic cancer labs: the scientist deciding which candidates go into an assay.</p>", "#2e86ab")}
 </div>
</div>''')

# 3. Solution
slide("The solution",
  "One patient's sequencing in. A simulation of their own tumour and immune system out.",
  f'''<div class="flow">
 <div><i>1</i><b>Their variants</b><span>A patient's tumour sequencing (VCF), annotated and filtered to the mutations that are really somatic</span></div>
 <div><i>2</i><b>What their immune system can see</b><span>The patient's own HLA type, and which mutated peptides it can present (MHCflurry)</span></div>
 <div><i>3</i><b>Their tumour, simulated</b><span>Cancer, normal, T, NK and macrophage cells follow rules taken from published measurements; the outcome emerges</span></div>
 <div class="last"><i>4</i><b>Reasons, not a score</b><span>Each result decomposes into named causes: oxygen, MHC-I loss, hormone drive, drug, immune kill</span></div>
</div>
<div class="cols three">
{card("Patient-specific", "<p>Driven by one person's variants and HLA type, not a cell line, a cohort or a virtual population.</p>", "#d9731f")}
{card("Mechanistic", "<p>No trained black box in the simulation. A scientist can open any result, find the cause, and dispute it.</p>", "#2e86ab")}
{card("Open and labelled", "<p>Apache 2.0. Every parameter carries a provenance label: measured, derived, calibrated, estimated or placeholder.</p>", "#76b900")}
</div>''',
  "Research software. It does not diagnose, treat or predict any patient's outcome.")

# 4. Evidence: TESLA
slide("Evidence · the targeting side",
  "On the field's public benchmark, our shipped ranking scored twice the like-for-like team median.",
  f'''<div class="split wide">
 <div class="chart">
  <div class="ctitle">Median per-patient AUPRC on TESLA peptides <span>higher is better</span></div>
  {bar("Chance", 0.043, 0.30, "#9aa3b2", "median per-patient base rate, 4.3%")}
  {bar("TESLA teams", 0.134, 0.30, "#2e86ab", "the five teams scored on all six patients")}
  {bar("Cognisom", 0.267, 0.30, "#d9731f", "shipped ranking, unchanged and not inspected first")}
  <div class="cnote">Both bounds were written down before the run (above 0.086, below 0.30) and both held. A third prediction, that tumour abundance would improve the ranking, was <b>refuted</b>, and we report it.</div>
 </div>
 <div class="stack">
  {card("What this is not", "<p><b>Not a leaderboard placement.</b> The teams called their own variants; TESLA handed us the peptides. This tests ranking alone, and the ranking power is MHCflurry's, which we run inside Cognisom.</p>", "#c2185b")}
  {card("A result we did not expect", "<p>On the same 503 peptides, ranking by the <b>measured</b> binding affinity scores 0.116. Our predicted presentation scores 0.270. A perfect binding assay would pick targets worse than the model we ship.</p>", "#76b900")}
 </div>
</div>''',
  "Data: Wells et al., Cell 2020, 608 peptide-MHC pairs, 37 validated. Per-patient spread for our ranking: 0.103 to 0.391.")

# 5. Evidence: biology + failures
slide("Evidence · the biology, and what failed",
  "Two simulated mechanisms survived tests on 1,109 real patient tumours. The tests that failed are published beside them.",
  f'''<div class="cols">
 <div class="stack">
  <div class="hero small"><b>1,109</b><span>patient tumours the model never saw, across four pre-specified tests</span></div>
  {card("Hypoxia to MHC-I", "<p>The model says low oxygen removes MHC-I protein without lowering its mRNA. Tested on 592 colorectal and 493 prostate tumours (TCGA): the prediction survived in both.</p>", "#76b900")}
  {card("Androgen receptor to proliferation", "<p>The model says AR signalling drives tumour-cell division. Tested on TCGA prostate tumours and 24 paired before-and-after-treatment samples (GEO): it survived.</p>", "#76b900")}
 </div>
 <div class="stack">
  <div class="fails"><h3>Published failures</h3>
   {li(["<b>Our one pre-specified outcome test was null</b> (p = 0.55). It stays on the record, unretired.",
        "<b>The demo tumour fails our own PSA rule.</b> The public page says so.",
        "<b>Only 2 of 34 kinetic constants survived</b> re-checking against their source papers.",
        "<b>A “100% concordance” metric of ours was circular.</b> Replacing it showed we were dropping every indel in a 429-patient cohort, missing 44% of its PARP candidates. Fixed and published."])}
  </div>
  <div class="ask">A surviving test is not proof. The platform as a whole is unproven, and we say that everywhere. What we can show is that when we are wrong, we find it and print it.</div>
 </div>
</div>''')

# 6. Landscape
slide("Landscape",
  "Others do parts of this. We have found none that is patient-specific, mechanistic and open.",
  '''<table class="matrix">
<tr><th></th><th>Starts from</th><th>How it reasons</th><th>Open?</th></tr>
<tr><td><b>Target predictors</b><br><span>NetMHCpan, MHCflurry</span></td><td>A patient's peptides and HLA</td><td>Ranks peptides well; no model of the tumour</td><td>MHCflurry is open. We run it inside Cognisom</td></tr>
<tr><td><b>Turbine.ai</b><br><span>Simulated Cell</span></td><td>Cell lines and PDX models</td><td>Mechanistic, interpretable signalling</td><td>Closed</td></tr>
<tr><td><b>Aitia</b><br><span>Gemini Digital Twins</span></td><td>Multiomic patient cohorts</td><td>Causal, at the level of a disease</td><td>Closed</td></tr>
<tr><td><b>Certara, Simulations Plus</b></td><td>Virtual populations</td><td>Mechanistic pharmacology models</td><td>Closed</td></tr>
<tr><td><b>PhysiCell</b></td><td>A tissue model built by hand</td><td>Mechanistic tissue simulation</td><td>Open. We ship a converter</td></tr>
<tr class="us"><td><b>Cognisom</b></td><td>One patient's own sequencing</td><td>Mechanistic tumour and immune simulation</td><td>Open, Apache 2.0</td></tr>
</table>''',
  "From public materials, December 2026. Emerging and far better funded: Chan Zuckerberg Biohub's Virtual Immune System and Arc Institute's virtual cell models. They predict what a cell does; we explain why.")

# 7. What exists
slide("What exists today",
  "Working software, built by one founder in about a year, live at cognisom.com.",
  f'''<div class="nums">
 <div><b>5,000+</b><span>automated tests run on every change</span></div>
 <div><b>11</b><span>engine modules — oxygen, hormones, drugs, immune cells, the cell cycle. 9 change a run; 2 only report</span></div>
 <div><b>406</b><span>curated biological entities in the library, parameters labelled by provenance</span></div>
 <div><b>49</b><span>dashboard pages, from a patient's variants to a simulated week of their tumour</span></div>
</div>
<div class="cols">
{card("Bio-USD: an open standard, already published", "<p>Our schema for carrying biology in OpenUSD, the 3D format behind film and industrial simulation. Apache 2.0, citable (DOI 10.5281/zenodo.23603569). Pixar's USD lead replied with three suggestions; we implemented all three. It is useful without our engine, which is how it spreads.</p>", "#d9731f")}
{card("A methods page generated from the code", "<p>The public description of what the engine computes is built from the engine itself, and a test fails if a module ships without one. The site cannot claim what the code does not do.</p>", "#2e86ab")}
</div>''')

# 8. Customers
slide("How we reach customers",
  "Free to try, proven in public, sold once a team depends on it.",
  f'''<div class="cols three tall">
{card("1 · Open-source adoption", "<p>The software and the Bio-USD standard are free on GitHub. A scientist can try them before anyone approves a purchase.</p><p>We ship a converter for PhysiCell output, so users of the main open cell simulator can adopt our standard without abandoning their work.</p>", "#d9731f")}
{card("2 · Direct outreach", "<p>Computational biologists and translational scientists, starting with Harvard-area cancer labs and Boston biotechs reached through the i-lab network.</p><p>The offer: a free run on one of their own samples.</p>", "#2e86ab")}
{card("3 · Public evidence", "<p>Every validation test is published, including the ones that fail. A scientist can check our claims before ever talking to us.</p><p>In a field tired of black boxes, that is the sales pitch.</p>", "#76b900")}
</div>
<div class="ask"><b>No paying customers yet.</b> Paid hosting, support and custom studies follow once a team depends on the tool.</div>''')

# 9. Business model
slide("Business model and market",
  "The software stays open. We earn from the services around it.",
  f'''<div class="cols">
 <div class="stack">
  {card("Revenue", li([
    "<b>Hosted runs.</b> Compute and convenience on a team's own samples",
    "<b>Support, private deployment and custom studies</b> for companies",
    "<b>Grants and philanthropy</b>, which fund validation"]), "#d9731f")}
  {card("The model is proven", "<p>Seqera gives away Nextflow and sells a hosted platform around it. There is no reimbursement model here: Cognisom is research software, not a treatment or a diagnostic.</p>", "#2e86ab")}
 </div>
 <div class="stack">
  <div class="mkt"><b>$5.7B <small>→</small> $25.1B</b><span><strong>Biosimulation software, 2026 to 2035.</strong> The market we sell into.</span><cite>Global Market Insights</cite></div>
  <div class="mkt alt"><b>$1.4B <small>→</small> $12.8B</b><span><strong>Neoantigen cancer vaccines, 2026 to 2036.</strong> The demand behind it: our customers' market, not ours.</span><cite>Meticulous Research</cite></div>
 </div>
</div>''',
  "A tool meant to lower the cost of treatment cannot itself be locked away. Market figures are third-party estimates and directional.")

# 10. Risks
slide("Risks and limits",
  "What could sink this, in our own words.",
  f'''<div class="cols three">
{card("Scientific", "<p>The model may not predict real biology well enough to be useful. It does not yet model antigen presentation and priming, so it begins with T cells that already recognise their target.</p>", "#c2185b")}
{card("Commercial", "<p>No customers, and open-source software is hard to monetise. Teams may use the free code and never pay for services.</p>", "#c2185b")}
{card("Team", "<p>One founder, part-time, with no cancer biologist yet.</p>", "#c2185b")}
{card("Competition", "<p>Biohub and Arc Institute are far better funded. Turbine.ai already sells mechanistic, interpretable cancer simulation to pharma.</p>", "#5b6373")}
{card("Regulatory", "<p>Research use only today. Any clinical use would need clinical validation and FDA review as Software as a Medical Device. That work has not begun.</p>", "#5b6373")}
{card("Untested at the bench", "<p>No prediction has been tested in a wet lab. The next step is exactly that: a test of predicted immune targets, registered in advance.</p>", "#5b6373")}
</div>''')

# 11. Team and ask
slide("Team and what comes next",
  "Built AI-first by one founder. The next hire is a scientist, and the first project is already defined.",
  f'''<div class="team">
 <div class="person">{avatar()}
  <div><h3>David Walker<span>Founder · Harvard Extension School student · Harvard Innovation Labs member</span></h3>
  {li(["<b>38 years in eyecare technology</b> at Essilor and Eyefinity, where he was VP of AcuityLogic and led its first AI products",
       "<b>Built Cognisom in about a year, working AI-first</b>, which is how one founder covers genomics, simulation and rendering",
       "<b>Names the cost of that speed:</b> the engineering runs ahead of the biology review, so the checking is built in, and it bites",
       "Author of Bio-USD, the published open standard"])}</div>
 </div>
 <div class="stack">
  <div class="next"><h3>The next twelve months</h3>
   <ol>
    <li><b>A cancer biologist</b> as scientific advisor. Those introductions are what we want most from the i-lab.</li>
    <li><b>Model priming</b>, where a neoantigen becomes a T-cell response. It is the first project for that scientist.</li>
    <li><b>A wet-lab test</b> of predicted targets, registered in advance and published either way.</li>
    <li><b>First research teams</b> running Cognisom on their own samples.</li>
   </ol>
  </div>
  <div class="contact"><b>david@eyentelligence.com</b> · cognisom.com<span>Research use only. Not for clinical use. No patient data of our own appears in this deck.</span></div>
 </div>
</div>''')

CSS = '''
<style>
@import url('https://fonts.googleapis.com/css2?family=Source+Serif+4:opsz,wght@8..60,400;8..60,600;8..60,700&family=IBM+Plex+Sans:wght@400;500;600&display=swap');
:root{--navy:#14213d;--ink:#17213a;--muted:#5b6373;--paper:#f7f6f2;--panel:#fff;--line:#d9dde3;--orange:#d9731f;--blue:#2e86ab;--green:#76b900;--red:#c2185b}
*{box-sizing:border-box}
@page{size:13.333in 7.5in;margin:0}
html,body{margin:0;padding:0;background:#777;font-family:'IBM Plex Sans',Arial,sans-serif;color:var(--ink);-webkit-print-color-adjust:exact;print-color-adjust:exact}
.slide{width:13.333in;height:7.5in;padding:0.55in 0.75in 0.5in;background:var(--paper);position:relative;overflow:hidden;page-break-after:always;break-after:page;display:flex;flex-direction:column;gap:0.24in;margin:0 auto}
@media screen{.slide{margin:12px auto;box-shadow:0 2px 12px rgba(0,0,0,.35)}}
.eyebrow{display:flex;justify-content:space-between;font-size:10.5pt;letter-spacing:.09em;text-transform:uppercase;color:var(--orange);font-weight:600}
h1,h2,h3{font-family:'Source Serif 4',Georgia,serif;margin:0;text-wrap:balance}
h2{font-size:27pt;line-height:1.14;font-weight:600;color:var(--navy);max-width:11.6in}
h3{font-size:14pt;font-weight:600;margin-bottom:5pt;color:var(--navy)}
h3 span{display:block;font-family:'IBM Plex Sans',Arial,sans-serif;font-size:10.5pt;color:var(--muted);font-weight:400;margin-top:2pt}
.body{flex:1;display:flex;flex-direction:column;gap:0.2in;min-height:0;justify-content:center}
.cols{display:grid;grid-template-columns:1fr 1fr;gap:0.26in;align-items:stretch}
.cols.three{grid-template-columns:1fr 1fr 1fr}
.stack{display:flex;flex-direction:column;gap:0.18in;justify-content:center}
.card{background:var(--panel);border:1px solid var(--line);border-top:4px solid var(--navy);border-radius:8px;padding:0.17in 0.22in;font-size:12.5pt;line-height:1.4}
.card p{margin:0}.card p+p{margin-top:8pt}
.tall .card{padding:0.24in 0.26in;font-size:13pt}
ul,ol{margin:0;padding-left:1.1em}li{margin:0 0 6pt}li:last-child{margin-bottom:0}
.foot{font-size:9.5pt;color:var(--muted);border-top:1px solid var(--line);padding-top:6pt;line-height:1.35}
cite{font-style:normal;font-size:9.5pt;color:var(--muted);display:block;margin-top:8pt}

.cover{background:radial-gradient(1200px 700px at 85% 110%,#24406f 0%,#14213d 55%);color:#f3f1ea;justify-content:space-between}
.cover .eyebrow{color:#f0a05a}
.cover-main{max-width:11in}
.brand{font-family:'Source Serif 4',Georgia,serif;font-size:22pt;font-weight:700;letter-spacing:.01em;color:#f0a05a;margin-bottom:0.22in}
.cover h1{font-size:40pt;line-height:1.1;font-weight:600;color:#fff}
.cover h1 em{font-style:normal;color:#f0a05a}
.lede{font-size:15.5pt;line-height:1.45;color:#d5dbe6;margin:0.3in 0 0;max-width:9.6in}
.chips{display:flex;flex-wrap:wrap;gap:7pt}
.chip{background:rgba(255,255,255,.1);border:1px solid rgba(255,255,255,.18);border-radius:999px;padding:4pt 12pt;font-size:10.5pt;color:#eef1f7}

.split{display:grid;grid-template-columns:0.9fr 1.1fr;gap:0.4in;align-items:center}
.split.wide{grid-template-columns:1.25fr 0.9fr;align-items:stretch}
.hero b{display:block;font-family:'Source Serif 4',Georgia,serif;font-size:84pt;font-weight:700;line-height:1;color:var(--orange);white-space:nowrap}
.hero b small{font-size:30pt;font-weight:400;color:var(--muted)}
.hero span{display:block;font-size:16pt;line-height:1.4;margin-top:0.16in;color:var(--ink)}
.hero.small{background:var(--navy);border-radius:8px;padding:0.16in 0.24in;display:flex;align-items:center;gap:0.22in}
.hero.small b{font-size:46pt;color:#f0a05a}
.hero.small span{margin:0;font-size:13pt;color:#e8ecf4}

.flow{display:grid;grid-template-columns:repeat(4,1fr);gap:0.16in}
.flow div{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:0.18in 0.2in;position:relative}
.flow div.last{background:var(--navy);border-color:var(--navy)}
.flow i{font-style:normal;font-family:'Source Serif 4',Georgia,serif;font-size:26pt;font-weight:700;color:var(--orange);line-height:1;display:block;margin-bottom:6pt}
.flow b{display:block;font-family:'Source Serif 4',Georgia,serif;font-size:14.5pt;color:var(--navy);margin-bottom:5pt;line-height:1.15}
.flow span{font-size:11.5pt;line-height:1.38;display:block}
.flow .last b{color:#fff}.flow .last span{color:#d5dbe6}.flow .last i{color:#f0a05a}

.chart{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:0.24in 0.3in;display:flex;flex-direction:column;gap:0.17in;justify-content:center}
.ctitle{font-weight:600;font-size:12.5pt;color:var(--navy);display:flex;justify-content:space-between}
.ctitle span{font-weight:400;color:var(--muted);font-size:10.5pt}
.bar{display:grid;grid-template-columns:1.25in 1fr;column-gap:0.14in;align-items:center}
.blabel{font-size:13pt;font-weight:600;text-align:right}
.btrack{display:flex;align-items:center;gap:9pt}
.bfill{height:0.4in;border-radius:0 5px 5px 0;min-width:3px}
.btrack b{font-family:'Source Serif 4',Georgia,serif;font-size:21pt;font-weight:700}
.bnote{grid-column:2;font-size:10.5pt;color:var(--muted);margin-top:2pt}
.cnote{font-size:11.5pt;line-height:1.4;border-top:1px solid var(--line);padding-top:0.13in}

.fails{background:#fff;border:1px solid var(--line);border-left:5px solid var(--red);border-radius:8px;padding:0.2in 0.26in;font-size:12.5pt;line-height:1.4}
.fails h3{color:var(--red)}
.ask{background:#eef5e3;border-left:5px solid var(--green);padding:0.15in 0.22in;font-size:13pt;line-height:1.42;border-radius:6px}

.matrix{width:100%;border-collapse:separate;border-spacing:0;font-size:12.5pt;background:var(--panel);border:1px solid var(--line);border-radius:8px;overflow:hidden}
.matrix th,.matrix td{border-bottom:1px solid var(--line);padding:7pt 14pt;text-align:left;vertical-align:middle;line-height:1.3}
.matrix th{background:var(--navy);color:#fff;font-weight:600;font-size:11pt;letter-spacing:.05em;text-transform:uppercase}
.matrix td span{color:var(--muted);font-size:10.5pt}
.matrix tr.us td{background:#fdf1e4;border-bottom:none;border-top:2px solid var(--orange);font-weight:600;color:var(--navy);font-size:13pt;padding:10pt 14pt}
.matrix tr.us td:first-child b{color:var(--orange);font-family:'Source Serif 4',Georgia,serif;font-size:17pt}

.nums{display:grid;grid-template-columns:repeat(4,1fr);gap:0.18in}
.nums div{background:var(--navy);border-radius:8px;padding:0.2in 0.22in}
.nums b{display:block;font-family:'Source Serif 4',Georgia,serif;font-size:40pt;font-weight:700;color:#f0a05a;line-height:1}
.nums span{font-size:11.5pt;color:#dfe5ef;line-height:1.35;display:block;margin-top:7pt}

.mkt{background:var(--navy);border-radius:8px;padding:0.22in 0.28in;color:#e8ecf4}
.mkt.alt{background:var(--panel);border:1px solid var(--line);color:var(--ink)}
.mkt b{display:block;font-family:'Source Serif 4',Georgia,serif;font-size:36pt;font-weight:700;color:#f0a05a;line-height:1.05}
.mkt.alt b{color:var(--blue)}
.mkt b small{font-weight:400;font-size:24pt;opacity:.7}
.mkt span{display:block;font-size:12.5pt;line-height:1.4;margin-top:6pt}
.mkt cite{color:inherit;opacity:.65;margin-top:5pt}

.team{display:grid;grid-template-columns:1.1fr 1fr;gap:0.3in;align-items:stretch}
.person{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:0.26in 0.28in;font-size:12.5pt;line-height:1.42;display:grid;grid-template-columns:1.05in 1fr;gap:0.22in;align-content:center}
.person h3{font-size:19pt;margin-bottom:10pt}
.avatar{width:1.05in;height:1.05in;border-radius:50%;background:var(--navy);color:#f0a05a;font-family:'Source Serif 4',Georgia,serif;font-weight:700;font-size:26pt;display:flex;align-items:center;justify-content:center;overflow:hidden}
.avatar img{width:100%;height:100%;object-fit:cover;display:block}
.next{background:var(--navy);border-radius:8px;padding:0.22in 0.28in;color:#e8ecf4;font-size:12.5pt;line-height:1.4}
.next h3{color:#f0a05a}.next b{color:#fff}
.contact{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:0.15in 0.22in;font-size:13pt}
.contact span{display:block;font-size:9.5pt;color:var(--muted);margin-top:4pt}
</style>'''

doc = ("<!doctype html><html><head><meta charset='utf-8'>"
       "<title>Cognisom · Harvard President's Innovation Challenge</title>"
       + CSS + "</head><body>" + "\n".join(S) + "</body></html>")
OUT_HTML.write_text(doc, encoding="utf-8")
print("html", OUT_HTML, len(S), "slides")
if "--pdf" in sys.argv:
    subprocess.run([CHROME, "--headless", "--no-sandbox", "--disable-gpu",
                    "--no-pdf-header-footer", "--virtual-time-budget=8000",
                    f"--print-to-pdf={OUT_PDF}", f"file://{OUT_HTML}"],
                   check=True, capture_output=True)
    print("pdf", OUT_PDF, OUT_PDF.stat().st_size, "bytes")
