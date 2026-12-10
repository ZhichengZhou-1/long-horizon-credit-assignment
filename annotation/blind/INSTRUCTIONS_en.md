# WebShop trajectory annotation: instructions

Thank you for helping! Please read these instructions completely before you start. The Chinese version `INSTRUCTIONS_zh.md` says the same.

## 1. What you are looking at

There are 50 trajectories. Each one records how a shopping agent (a large language model) tried to complete one shopping task on WebShop, a simulated shopping website. The goal is one sentence, for example "find black running shoes in size 9, price lower than 60 dollars".

At every step the agent reads a text version of the current web page, writes its reasoning (in English), and then takes one action:

- `search[query]`: type a query on the search page;
- `click[item]`: click one clickable item on the current page, such as a product ID (e.g. `B09XXXXXXX`), a product option (color, size, ...), `Next >`, `< Prev`, `Back to Search`, `Description`, `Features`, `Reviews`, `Buy Now`.

At every step the agent also sees the pages and actions of its two previous steps.

When the agent clicks `Buy Now` the trajectory ends and the environment scores the purchased product against the goal (0 to 1): the better the product type, attributes, selected options (color, size, ...) and price match the goal, the higher the score. **Only a score of 1.0 counts as success**; anything below 1.0 is a failure. If the agent has not bought anything within 15 steps, the trajectory also ends, with score 0.

**The trajectory pages do not show any trajectory's score or outcome.** Judge it yourself after reading all the steps (see section 2).

## 2. What to label

Label each trajectory in two parts.

**First, judge the outcome** (`judged_outcome`).

- `success`: the agent bought something, and you think the product fully matches the goal in type, attributes, options (color, size, ...) and price;
- `failure`: the agent bought nothing within 15 steps, or the product it bought does not match the goal in some respect;
- `unsure`: you cannot tell, e.g. the pages do not show an attribute the goal asks for.

**Then, find the decisive error** (`decisive_step`). For a trajectory you judged `success`, write `NONE`. For one you judged `failure` or `unsure`, treat it as a failure and find its **decisive error**:

> The **decisive error** is the **earliest** step that meets both conditions:

1. the action the agent took at this step made later success unlikely;
2. if only this step's action were replaced by another action available at that moment, and the same agent then continued in its usual way, the trajectory would **very likely succeed** (score 1.0).

Notes:

- Only the action at **this step** changes. The later steps are still taken by the agent itself; do not assume it gets every later step right.
- The replacement must be possible at that moment: clicking another item on that page, or, if the agent was on the search page, a different query.
- If several steps meet the conditions, label the **earliest** one.
- A decisive error can be anywhere: at the start, in the middle, or at the last step. Judge only from the trajectory itself.
- If you think it failed but there is **no single decisive step**, also label `NONE`. For example: at least two steps would have to change; or no single change would make success likely.

The examples below are made up (not from this set) and only illustrate the rule:

- The goal asks for black running shoes. At step 2 the search results include a matching black pair, but the agent opens a white pair and later buys it. → step 2.
- The agent is already on the right product page, but at step 4 it selects size 8 (the goal says 9) and then buys. → step 4.
- At the last step the agent clicks `Buy Now` without having selected the color; had it selected the color at this step instead, it would very likely have picked the right one and then bought. → the last step.
- The query at step 1 is too broad and returns only unsuitable products; a more specific query would have found the target product. → step 1.
- The agent makes one mistake at step 3 and another at step 6, and fixing either one alone is not enough. → `NONE`.

## 3. What to fill in

Copy `labels_template.csv`, rename it to `labels_<your initials>.csv`, and fill in one row per trajectory:

- `anon_id`: the trajectory ID, already filled in (T01–T50); do not change it.
- `judged_outcome`: your judgment of the outcome: `success`, `failure` or `unsure`.
- `decisive_step`: the step number of the decisive error, i.e. the Step number shown on the trajectory page (starting from 1), or `NONE`.
- `confidence`: how sure you are about `decisive_step`, also when it is `NONE`. 1 = not sure, partly a guess; 2 = fairly sure; 3 = very sure.
- `notes`: what the agent should have done instead at that step and why; for `NONE`, briefly why; anything you were unsure about when judging the outcome. Please write something whenever you can; one or two sentences are enough.

You can use Excel, Numbers, Google Sheets or a text editor; keep the file in CSV format (UTF-8) when saving.

## 4. Rules

- The two annotators work **independently**. Until you have handed in your file, do not discuss these trajectories with anyone, including the other annotator.
- Use only this material. If you have access to the project's code repository, **do not open the repo's `results/` folder** until you are done, and do not look at any experiment output, analysis report, paper draft or slides: they contain our methods' conclusions and would bias your judgment.
- Do not use AI tools (ChatGPT, Claude, ...) to help you decide.
- You can work in several sessions; going in ID order is recommended. There are about 440 steps in total; expect about 3–6 minutes per trajectory, about 3–5 hours overall.
- If a trajectory page looks broken (garbled or missing text), say so in `notes` and tell the organizer. Talk only about the technical problem, not about how to label.
- When you are done, send your CSV to the organizer.

## 5. Reading a trajectory page

Open `index.html` in a web browser and click an ID. Each page starts with the shopping goal, followed by the steps in order. Pages after the agent's last action are not shown, and neither is the score or the outcome:

- **Page**: the text of the web page the agent saw at this step. Framed items are clickable.
- **Reasoning**: the agent's own reasoning, verbatim. In the few steps where the output is not well formed and the reasoning cannot be separated, the whole output is shown verbatim.
- **Action**: the action the environment received. If that action was not possible on the page (e.g. it clicked something that is not on the page, or its output contained no valid action), the environment did nothing and the page stayed the same; the page says so.

Also:

- Actions are lower-cased, so the product ID `B09XXXXXXX` appears as `click[b09xxxxxxx]`.
- Clicking an option (color, size, ...) does not change the page text, and the page does not show which options are selected. To know what the agent selected, look at its earlier actions.
