# PNS for E-Commerce — Personalised Notification System

E-commerce companies usually send the same promotion to everyone. This project builds an end-to-end pipeline that turns **one customer record into one ready-to-send retention notification**. It decides who should get a message, through which channel, with how much discount (if any), and then writes the text.

```
customer record ─► churn probability ─► risk tier + segment ─► priority ─► discount + channel ─► message
     (data)          (machine learning)      (fuzzy logic)      (Mamdani)    (Mamdani + rule)   (LLM + guardrail)
```

## Three AI techniques, one decision

| Step | Technique | What it does |
|---|---|---|
| Churn prediction | Supervised ML (scikit-learn) | Logistic regression, random forest and gradient boosting are compared. The best model on the validation set scores every customer with a churn probability. |
| Risk tier and segment | Fuzzy sets and operators | Risk is *low / medium / high*. Each segment is a fuzzy IF–THEN rule with two behaviours. The rules were found in the training data, and the corner points of *low* and *high* are training-data percentiles (see [Segments](#segments)). |
| Priority and discount | Two-stage Mamdani inference | FIS-1 combines churn probability and lifetime value into an intervention priority (0–100). FIS-2 combines priority and discount usage into a maximum discount of 0, 5, 10, 15 or 20 %. Low-risk customers never get a discount. |
| Channel | Simple rule (not fuzzy) | Email and app usage are each divided by the training median, and the larger ratio wins. If both are below the median, the customer gets an SMS. |
| Message | LLM with guardrails | The LLM writes the text, then a check verifies it. If the check fails, the text is regenerated once, and after a second failure a safe template is used instead. The LLM never decides the discount. |

The fuzzy logic is written from scratch with NumPy. The LLM may act only inside company rules.

## Segments

The segment rules were searched in the data instead of being guessed. All 800 candidates (every numeric column as *low* or *high*, alone or in pairs) were compared on the training set, and the rule with the strongest rise in churn was taken first. The search was then repeated on the remaining customers. A rule was kept only if it found at least 2 % extra churners on the validation set, which left four rules plus *standard*.

| Segment | Rule | Message idea | Test customers | Churn rate |
|---|---|---|---:|---:|
| `valuable_caller` | Many support calls AND high lifetime value | Apology and personal help | 892 | 67.9 % |
| `cart_abandoner` | High cart abandonment AND few purchases | Help to finish an order | 1,712 | 45.3 % |
| `young_full_price` | Low age AND low discount usage | Introduce a discount | 801 | 39.6 % |
| `dormant` | Long time since last purchase AND few purchases | "We miss you" | 476 | 38.4 % |
| `standard` | None of the above | Personal suggestion | 3,619 | 7.9 % |

For `dormant`, the search picked short sessions as the second behaviour. *Few purchases* works about equally well and is easier to explain, so it is used instead.

## Results (test set, 7,500 customers)

- **Churn model:** gradient boosting, test AUC **0.929**; recall 0.79 and precision 0.92 for churners. No single column gives a sign of data leakage, but one pair of columns looks too perfect (see [Limitations](#limitations)).
- **Reaching the right customers:**

| Decision | Customers | Share who really churned |
|---|---:|---:|
| Retention message (every medium- and high-risk customer) | 2,221 | 82.7 % |
| of these, with a discount | 1,770 | 87.0 % |
| Thank-you message (low risk, higher priority) | 1,520 | 5.7 % |
| No message (low risk, low priority) | 3,759 | 6.5 % |

  The retention messages reach **84.8 %** of all customers who churned. These are the system's decisions on historical data; no message was really sent.

- **Segments:** Cramér's V between segment and churn is **0.48**, and 92.4 % of the risky customers are in a named segment. When the behaviours behind a risky customer's segment are set to the median, the predicted churn probability falls by 0.57 on average.
- **Guardrail:** every message is checked before it is accepted. The check covers the discount cap, a missing approved discount, the channel length limit (push 120, SMS 160, email 600 characters), forbidden promises, unfilled placeholders such as `[Link]`, customer details written as numbers, hints that the customer is being tracked, and money hidden in other forms such as "fifteen percent", "$5 off" or "free shipping".
- **Trial with a real LLM:** in one Colab run with Gemini on 20 demo customers, 16 needed a message. 11 passed the check the first time and 5 after one rewrite. None fell back to the safe template.

## Repository contents

| Path | Description |
|---|---|
| `Personalised_Notification_System.ipynb` | The whole project, executed with outputs (Parts 1–7, messages written by Gemini) |
| `ecommerce_customer_churn_dataset.csv` | 50,000 customers, 25 columns, target `Churned` (28.9 % churn) |
| `docs/2026-12-06-bildirim-sistemi-tasarim.md` | First design document (in Turkish); the notebook has changed since, including the segments |
| `docs/superpowers/plans/2026-12-06-bildirim-sistemi.md` | First implementation plan (in Turkish) |

## How to run

**Google Colab:** upload the notebook and the CSV file, then choose `Runtime → Run all`. It finishes in about a minute on the free CPU runtime.

**Locally:**

```bash
pip install numpy pandas scikit-learn matplotlib jupyter
jupyter notebook Personalised_Notification_System.ipynb
```

**No API key is needed.** Without one, a rule-based stand-in (`mock_llm`) writes the messages, so the notebook always runs. To use a real LLM (Google Gemini):

- **Colab:** add your key to Secrets with the name `GEMINI_API_KEY` and turn on notebook access.
- **Locally:** install the SDK and set the key before starting Jupyter:

```bash
pip install google-genai
export GEMINI_API_KEY=...        # PowerShell: $env:GEMINI_API_KEY="..."
```

Never write the key into the notebook. The results above come from Colab; other library versions can change the counts slightly.

## Limitations

- **Channel, message type and offer decisions are rules, not learned.** The dataset has no record of which channel, message or offer a customer responded to, so in real use these rules should be tuned with A/B tests.
- **Membership functions and rule tables come from expert judgement.** The data variables are anchored on data percentiles; the churn-risk thresholds were set by hand. The segment rules were found in the data, but their names and messages were written by hand.
- **The segments show what goes together with leaving, not a proven cause.** They were chosen with churn data, so a clear relation with churn is expected.
- **One pattern looks too perfect.** All 633 test customers with a lifetime value in the top quarter and more than five support calls churned (29 % of all churners). The dataset may be partly synthetic, or the calls may have been recorded while the customer was leaving. Without this group the test AUC is 0.90.
- **`young_full_price` uses age.** A company should check whether this is acceptable. The message never mentions age.
- **The effect of the messages and the discount was not measured.** The data does not show whether they actually keep a customer; only an experiment can.
- **Some data values look implausible** (for example an age of 200 or a negative number of purchases). They affect about 0.7 % of the rows and were left unchanged.

## Author

Yavuz Acer
