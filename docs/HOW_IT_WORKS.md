# How it works: a guided tour

This walks through the project one step at a time, in plain language. Each step says **what it
does**, **why**, and **which file does it**. No medical or machine-learning background needed.

**Contents**
1. [The data: real doctors' decisions](#1-the-data-real-doctors-decisions)
2. [Measuring the scan](#2-measuring-the-scan)
3. [Making the decision](#3-making-the-decision)
4. [Knowing when to ask the doctor](#4-knowing-when-to-ask-the-doctor)
5. [Writing it up](#5-writing-it-up)
6. [Testing it fairly](#6-testing-it-fairly)
7. [What doctors do that the rules don't](#7-what-doctors-do-that-the-rules-dont)
8. [The app](#8-the-app)

---

## 1. The data: real doctors' decisions

To know whether the AI makes good suggestions, I needed **real decisions made by real eye doctors**.
They come from a public clinical trial called **TREX-DME**, released in a dataset called OLIVES.

The catch: to protect patient privacy, the spreadsheets had the **visit dates removed**. Without
dates, you can't tell how many weeks the doctor waited between injections, and that gap *is* the
decision.

**The trick:** a second sheet still had the visit timing (in weeks), but no patient names. Both
sheets list each patient's **eye-chart score at every visit**, and that sequence of scores is
nearly unique to each patient, like a fingerprint. Matching the sequences links the two sheets.
That recovered the timing for **1,771 of 1,816 visits**.

Once you know the gaps, the doctor's decision at each visit is easy to read off:
- next gap **longer** → the doctor chose **EXTEND** (448 times)
- **about the same** → **MAINTAIN** (656 times)
- **shorter** → **SHORTEN** (180 times)

The eye scans themselves were inside a 34 GB archive. Rather than download all of it, a script
streams out only the scans needed (~4 GB).

> Code: [`visentia_te/data/olives.py`](../visentia_te/data/olives.py) (matching the sheets),
> [`scripts/fetch_olives_trex.py`](../scripts/fetch_olives_trex.py) (getting the scans)

---

## 2. Measuring the scan

An OCT scan is a cross-section picture of the retina. The single most important number is
**how thick the retina is at its centre** (called **CST**), because swelling makes it thicker.

![What the AI finds on a scan](images/oct_explained.png)

### First attempt: guess the thickness from the picture
I first trained an AI to look at the scan and **directly guess** the thickness. It was off by
~30 µm on average. That sounds small, but the rulebook's "extend vs. keep" line is only about
**30 µm wide**, so the error was as big as the decision itself. It got many decisions wrong.

### Better approach: measure it, the way the scanner does
So instead I trained an AI to **trace the two edges of the retina**, the top (yellow) and the
bottom (green), and then **measure the distance between them**, like using a ruler.

- It learned from a *different* dataset (Duke) where experts had traced these edges by hand.
- On those scans, its tracing is **closer to each expert than the two experts are to each other**.
- It never saw a single trial scan while learning, yet on the trial it matches the scanner's
  own thickness reading to within **~12 µm**.

![Traced edges on trial scans; the title of each shows the scanner's number vs. ours](../eval/figures/layers_on_olives.png)

A second AI marks **fluid** (the red areas): pockets of leaked liquid that show the disease is active.

![Fluid found by the AI (green) vs. by an expert (red)](../eval/figures/seg_examples.png)

### Catching bad measurements
Sometimes the tracing fails, for example on a blurry scan. I found these cases share a sign: the
measured thickness **jumps around wildly** inside the small central circle. When that happens
(1.4% of scans), the visit is marked "image quality failed" and sent to the doctor.

> Code: [`visentia_te/imaging/layers.py`](../visentia_te/imaging/layers.py) (tracing + measuring),
> [`visentia_te/imaging/seg.py`](../visentia_te/imaging/seg.py) (fluid),
> [`scripts/train_layers.py`](../scripts/train_layers.py) (training)

---

## 3. Making the decision

The decision itself is **not** made by a black-box AI. It's a short, readable rulebook, the same
one the trial's doctors were given:

```mermaid
flowchart TD
    S["First 4 visits:<br/>monthly injections, no decision yet"] --> G{"Is the retina<br/>thinner than 325 µm?"}
    G -- no --> M4["Keep coming every 4 weeks"]
    G -- yes --> R["Save today's thickness<br/>as the patient's REFERENCE"]
    R --> C{"Next visits: how much thicker<br/>than the reference?"}
    C -- "up to 10%" --> E["EXTEND: wait 2 weeks longer"]
    C -- "10–20%" --> K["MAINTAIN: same gap"]
    C -- "over 20%" --> SH["SHORTEN: come 2 weeks sooner"]
```

The gap always stays between **4 and 16 weeks**. All the numbers live in one settings file,
[`configs/protocol.yaml`](../configs/protocol.yaml), so a clinic with a different rulebook just
edits that file.

I added two **safety rules** of my own:
- If the patient's **eyesight dropped** by 5+ letters on the eye chart, never extend.
- If the AI is **unsure** (next section), don't extend. Hold steady and ask the doctor.

Every decision comes with a **plain-English explanation**, e.g.
*"CST 385 vs reference 321 (+20.1%) > +20% → shorten"*.

> Code: [`visentia_te/engine/protocol.py`](../visentia_te/engine/protocol.py)

---

## 4. Knowing when to ask the doctor

Every measurement has some wobble. The AI estimates how much for each scan. If that wobble could
push the result **across one of the rulebook's lines**, it **flags** the visit (⚑) instead of
guessing.

For example, if thickness is +19% and the line is at +20%, a small error flips the decision, so
it asks the doctor.

This matters because the flags land in the right places. The AI flags about **12%** of visits.
On the visits it doesn't flag, its call matches the scanner-based call **93%** of the time. On
the visits it does flag, only **40%** match. So the flag really does catch the risky cases.

---

## 5. Writing it up

After the decision, the copilot drafts the paperwork a clinic needs:

| Draft | What it is |
|---|---|
| **Clinic note** | A short summary for the medical record |
| **Patient message** | A simple text for the patient: when to come back and why (written at a middle-school reading level) |
| **Appointment** | The next visit date, skipping weekends and holidays |
| **FHIR record** | The same information in the standard format hospital systems use |

The note and message can be written by **Claude**, a large language model. Language models
sometimes make things up, so there's a **fact-checker**: every number in the draft must match a
real number from the visit. If the draft invents a number, it's rejected and rewritten. If that
fails too, a fill-in-the-blank template is used instead. The patient message is also never
allowed to say a visit is "booked" until the doctor approves.

The doctor then **approves or overrides**. An override requires a reason, and every choice is
saved. That saved history is exactly the data you'd need to teach the AI what doctors do
differently (section 7).

> Code: [`visentia_te/agent/`](../visentia_te/agent/): `note.py`, `patient_message.py`,
> `grounding.py` (fact-checker), `scheduler.py`, `fhir.py`, `review.py`

---

## 6. Testing it fairly

**The test:** replay the trial. At every one of the doctors' real visits, feed the copilot the
same scan the doctor saw and compare its suggestion with what the doctor actually did.

**The fairness rule:** the AI is never graded on patients it learned from. It's like studying
with one set of practice questions and taking the exam with different ones. Patients are split
into 5 groups; each group is tested by an AI trained on the other 4. Both eyes of the same
person always stay in the same group, so the AI can't cheat by recognising a patient's other eye.

**Results:**

On the 449 decisions where the patient had scans:

| | Matches the doctors |
|---|---|
| Always say "MAINTAIN" (a lazy baseline) | 50% |
| Rulebook + AI's thickness measurement | 60% |
| Rulebook + the scanner's own measurement (best case) | 65% |

On all 1,284 decisions (using the scanner's measurement), the rulebook matches 64% and an AI
trained on doctors' past choices matches 69%, covered in section 7.

Two takeaways:
- **The measurement is now good enough.** With the AI's measurement, the rulebook makes the same
  call it would make with the scanner's 91% of the time. My first "guess the thickness" model
  managed 81%.
- **The rulebook itself is the bigger gap.** Even with perfect measurements, it matches doctors
  only 65% of the time, because doctors use judgment beyond the written rules.

> Code: [`scripts/eval_engine.py`](../scripts/eval_engine.py), [`scripts/eval_cst_sources.py`](../scripts/eval_cst_sources.py).
> All numbers: [`eval/results/`](../eval/results/)

---

## 7. What doctors do that the rules don't

To find out, I trained a model to **predict what the doctor would do**, from the same
information the doctor had. It matched doctors **69%** of the time vs the rulebook's **64%**.
That improvement is real, not luck: I checked it statistically.

What it learned doctors pay attention to:

![What the doctors respond to](../eval/figures/learned_policy_importance.png)

- **How thick the retina is overall**, not just the change from the reference.
- **How long the current gap already is.** When the rulebook says "extend", doctors do it 70% of
  the time at short gaps (4–6 weeks) but only about half the time at 8+ weeks. They get more
  careful the longer a patient goes between shots.

**Important:** copying doctors isn't the same as better results for patients. This model doesn't
make fewer risky extensions, so it shouldn't replace the rulebook. It's useful for explaining
disagreements, and it's a starting point for learning from how patients' vision actually turned out.

> Code: [`scripts/learned_policy.py`](../scripts/learned_policy.py)

---

## 8. The app

The app ([`app/streamlit_app.py`](../app/streamlit_app.py)) lets you replay any trial patient,
visit by visit, as if you were the doctor:

**Visit review:** the suggestion (or ⚑ flag) and why, next to what the real doctor did; the scan
with the AI's tracing; the drafts; and approve / override buttons.

![Visit review](images/app_visit.png)

**Eye timeline:** the patient's thickness over time (scanner vs AI), the rulebook's lines, and
every decision.

![Eye timeline](images/app_timeline.png)

**Validation:** all the test results in one place.

Try switching **"CST source"** in the sidebar from *Geometric* to *CNN regression* (the first
"guess the thickness" model). You'll see some suggestions change, which shows why measuring
carefully matters.
