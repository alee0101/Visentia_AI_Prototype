# Eye-Injection Scheduling Copilot

**An AI assistant that helps eye doctors decide *when* a patient should come back for their next eye injection.**

It looks at a scan of the patient's eye and measures how swollen the retina is. Then it suggests
"come back later", "same as last time" or "come back sooner", explains why, and drafts the
paperwork. **The doctor always makes the final call.**

![The app: the AI's suggestion, the eye scan, and the reasoning](docs/images/app_visit.png)

---

## The problem, in plain English

- **Diabetes can damage the eye.** It can make fluid leak into the **retina**, the light-sensing
  layer at the back of the eye. The retina swells up and vision gets blurry. This is called
  *diabetic macular edema*, and it's one of the most common causes of vision loss.
- **The treatment is an injection into the eye** that stops the leaking. It wears off, so patients
  need another one every **4 to 16 weeks**, often for years.
- **Doctors use a strategy called "treat-and-extend."** At every visit they scan the eye:
  - retina still dry → **wait 2 weeks longer** before the next shot (**EXTEND**)
  - a little swelling → **keep the same gap** (**MAINTAIN**)
  - swelling is back → **come back 2 weeks sooner** (**SHORTEN**)
- **The scan is called OCT.** It's like an ultrasound, but with light: it shows a cross-section
  of the retina. The key number is **how thick the retina is** at its centre. Swelling makes it thicker.

Doctors make this call dozens of times a day. It mostly comes down to **measuring the scan
carefully and following a rule**, which is exactly the kind of thing an AI can help with.

![What the AI finds on a scan](docs/images/oct_explained.png)

---

## What this project does (4 steps)

```mermaid
flowchart LR
    A["1. Eye scan<br/>(OCT)"] --> B["2. Measure<br/>AI finds the retina's edges<br/>and any fluid"]
    B --> C["3. Decide<br/>apply the doctors' rulebook<br/>flag anything unsure"]
    C --> D["4. Write up<br/>draft note, patient message,<br/>next appointment"]
    D --> E["Doctor approves<br/>or changes it"]
```

| Step | What happens | Main code |
|---|---|---|
| **1. Scan** | Load the eye scans and the patient's history | [`visentia_te/data/`](visentia_te/data/) |
| **2. Measure** | An AI model traces the top and bottom edges of the retina; the distance between them is the thickness. Another model spots fluid. | [`visentia_te/imaging/`](visentia_te/imaging/) |
| **3. Decide** | Compare today's thickness with the patient's "reference" (their thickness when the treatment started working) and apply the rule above. If the measurement is too uncertain to be sure, **flag it for the doctor** instead of guessing. | [`visentia_te/engine/`](visentia_te/engine/), rules in [`configs/protocol.yaml`](configs/protocol.yaml) |
| **4. Write up** | Draft the clinic note and a simple message to the patient (optionally with Claude), and book the next appointment. A built-in fact-checker makes sure **every number in the draft is real**. | [`visentia_te/agent/`](visentia_te/agent/) |

The main idea: **AI measures, a clear rulebook decides, the language model only writes, and a
doctor signs off.** Each part can be checked on its own.

For a step-by-step tour with pictures, see **[How it works](docs/HOW_IT_WORKS.md)**.

---

## Does it actually work?

I tested it on a **real clinical trial**: 115 patient eyes and 1,284 real decisions made by
real retina doctors. Every result is measured on patients the AI never trained on.

| Question | Answer |
|---|---|
| Can the AI measure retina thickness accurately? | **Yes.** On the trial's scans it's off from the scanner's own reading by about **12 micrometres** on average, around 1/6 the width of a human hair. On scans where experts traced the retina by hand, the AI's tracing is closer to each expert than the two experts are to each other. |
| Does that measurement lead to the right decision? | **91% of the time** it makes the same call it would make with the scanner's own measurement. My first attempt, which estimated thickness instead of measuring it, got 81%. |
| Does it know when it's unsure? | **Yes.** It flags about 12% of visits for the doctor. Flagged visits are where it's most likely to be wrong: it gets 60% of them wrong, compared with 7% of the visits it doesn't flag. |
| Does the rulebook match what doctors actually do? | **Only about 64% of the time**, even with perfect measurements. Doctors use judgment the rules don't capture. |
| Can the AI learn that judgment? | **Partly.** A model trained on the doctors' past choices matches them **69%** of the time. It learned that doctors look at the retina's overall thickness, not just the change, and are slower to extend when a patient already goes a long time between shots. |

Full technical write-up: **[docs/REPORT.md](docs/REPORT.md)**.

---

## Try it

You need a Mac or Linux machine with Python 3.10 or newer.

```bash
# 1. Set up (one time)
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[fetch,app,dev]"

# 2. Download the data (≈4 GB, about 30 minutes) and train the models (≈2.5 hours)
scripts/reproduce.sh

# 3. Open the app in your browser at http://localhost:8501
streamlit run app/streamlit_app.py
```

- **Live AI writing (optional):** put `ANTHROPIC_API_KEY=your-key` in a file called `.env`. Without it,
  the app uses fill-in-the-blank templates and needs no internet.
- **Tests:** `pytest` runs the checks. Before you download data, the checks that need data are skipped and the rest pass.
- **Walkthrough:** see [docs/DEMO.md](docs/DEMO.md) for a 7-minute tour of the app.

---

## What's in each folder

```
app/                  the web app you click around in
configs/protocol.yaml the doctors' rulebook (thresholds, min/max gap between visits)
visentia_te/
  data/               reads the trial spreadsheets and eye scans
  imaging/            the AI models that look at scans (thickness, fluid)
  engine/             the rulebook logic that turns measurements into a decision
  agent/              writes the note and patient message, books the slot, fact-checks numbers
  demo.py             glue code the app uses
scripts/              one script per step: download, train, evaluate
tests/                automatic checks that the code does what it should
eval/results/         every number reported (JSON / CSV)
eval/figures/         charts and example images
docs/                 how it works, technical report, demo script
```

---

## Words you'll see

| Word | Meaning |
|---|---|
| **Retina** | The thin, light-sensing layer at the back of the eye |
| **OCT** | A scan that shows a cross-section of the retina (like an ultrasound, but with light) |
| **CST** | *Central subfield thickness*: how thick the centre of the retina is, in micrometres (µm) |
| **Fluid (IRF / SRF)** | Pockets of leaked fluid inside (IRF) or under (SRF) the retina, a sign the disease is active |
| **Anti-VEGF injection** | The eye medicine that stops the leaking |
| **Treat-and-extend (T&E)** | Inject at every visit, and stretch or shrink the gap to the next visit based on the scan |
| **Reference thickness** | The patient's thickness when treatment started working; later visits are compared to it |
| **Flag** | The AI isn't sure, so it hands the decision to the doctor instead of guessing |
| **ILM / BM** | The top edge (ILM) and bottom edge (Bruch's membrane) of the retina |
| **FHIR** | The standard data format hospitals use to exchange medical records |
| **Cross-validation** | Testing on patients held out from training, so the score is honest |

---

## Data used

- **[OLIVES](https://zenodo.org/records/7105232)** (CC-BY-4.0): eye scans and visit records from the
  TREX-DME clinical trial. This is where the real doctor decisions come from.
- **[Duke DME dataset](https://people.duke.edu/~sf59/software.html)** (Chiu et al., 2015): 110 scans where
  experts traced the retina's edges and the fluid by hand. The measuring models learned from these.

## Honest limits

- **Not a medical device.** It's a research prototype, and a doctor makes every decision.
- **Narrow testing.** It was tested on one condition (diabetic swelling), one trial and 56 patients with scans.
- **Past decisions only.** It's checked against what doctors *did* in the past, not against how
  patients' vision turned out.
