# PNS for E-Commerce — Personalised Notification System

Term project for **MIS443 Applied AI in Business**, İzmir Bakırçay University, Department of Management Information Systems (Fall 2026).

E-commerce companies usually send the same promotion to everyone. This project builds an end-to-end pipeline that turns **one customer record into one ready-to-send retention notification**. It decides who should get a message, through which channel, with how much discount (if any), and then writes the text.

```
customer record ─► churn probability ─► risk tier + segment ─► priority ─► discount + channel ─► message
     (data)          (machine learning)      (fuzzy logic)      (Mamdani)    (Mamdani + rule)   (LLM agent + guardrail)
```

## Three AI techniques, one decision

| Step | Technique | What it does |
|---|---|---|
| Churn prediction | Supervised ML (scikit-learn) | Logistic regression, random forest and gradient boosting are compared. The best model on the validation set scores every customer with a churn probability. |
| Risk tier and segment | Fuzzy sets and operators | Risk is *low / medium / high*. The six segments are *discount seeker*, *loyal high-value*, *dormant*, *complainer*, *returner* and *standard*. They are defined by fuzzy IF–THEN rules whose membership functions come from training-data percentiles. |
| Priority and discount | Two-stage Mamdani inference | FIS-1 combines churn probability and lifetime value into an intervention priority (0–100). FIS-2 combines priority and discount usage into a maximum discount of 0, 5, 10, 15 or 20 %. Low-risk customers never get a discount. |
| Channel | Simple rule (not fuzzy) | Email and app usage are each divided by the training median, and the larger ratio wins. If both are below the median, the customer gets an SMS. |
| Message | Generative-AI agent with guardrails | The agent writes the text, then a check verifies it. If the check fails, the text is regenerated once, and after a second failure a safe template is used instead. The agent never decides the discount. |

The fuzzy logic is written from scratch with NumPy, in the same style as the course's Week 8 notebook. The agent follows the "act only inside company rules" idea from Week 3.

## Results (test set, 7,500 customers)

- **Churn model:** gradient boosting, test AUC **0.929**; recall 0.79 and precision 0.92 for churners. No single column gives a sign of data leakage.
- **Reaching the right customers:**

| Decision | Customers | Share who really churned |
|---|---:|---:|
| Retention message (every medium- and high-risk customer) | 2,221 | 82.7 % |
| of these, with a discount | 1,770 | 87.0 % |
| Thank-you message (low risk, higher priority) | 1,520 | 5.7 % |
| No message (low risk, low priority) | 3,759 | 6.5 % |

  The retention messages reach **84.8 %** of all customers who churned. These are the system's decisions on historical data; no message was really sent.

- **Guardrail:** every message is checked before it is accepted. The check covers the discount cap, a missing approved discount, the channel length limit (push 120, SMS 160, email 600 characters), forbidden promises, unfilled placeholders such as `[Link]`, customer details written as numbers, and money hidden in other forms such as "fifteen percent", "$5 off" or "free shipping".
- **Trial with a real LLM:** in one Colab run with Gemini on 20 demo customers, 16 needed a message. 6 passed the check the first time, 5 after one rewrite, and 5 fell back to the safe template.

## Repository contents

| Path | Description |
|---|---|
| `Personalised_Notification_System.ipynb` | The whole project, executed with outputs (Parts 1–7, messages written by `MockLLM`) |
| `ecommerce_customer_churn_dataset.csv` | 50,000 customers, 25 columns, target `Churned` (28.9 % churn) |
| `docs/2026-12-06-bildirim-sistemi-tasarim.md` | First design document (in Turkish); the notebook has changed since |
| `docs/superpowers/plans/2026-12-06-bildirim-sistemi.md` | First implementation plan (in Turkish) |

## How to run

**Google Colab:** upload the notebook and the CSV file, then choose `Runtime → Run all`. It finishes in about a minute on the free CPU runtime.

**Locally:**

```bash
pip install numpy pandas scikit-learn matplotlib jupyter
jupyter notebook Personalised_Notification_System.ipynb
```

**No API key is needed.** Without one, a rule-based `MockLLM` writes the messages, so the notebook always runs. To use a real LLM (Google Gemini):

- **Colab:** add your key to Secrets with the name `GEMINI_API_KEY` and turn on notebook access.
- **Locally:** install the SDK and set the key before starting Jupyter:

```bash
pip install google-genai
export GEMINI_API_KEY=...        # PowerShell: $env:GEMINI_API_KEY="..."
```

Never write the key into the notebook. The results above come from Colab; other library versions can change the counts slightly.

## Limitations

- **Channel, message type and offer decisions are rules, not learned.** The dataset has no record of which channel, message or offer a customer responded to, so in real use these rules should be tuned with A/B tests.
- **Membership functions and rule tables come from expert judgement.** The data variables are anchored on data percentiles; the churn-risk thresholds were set by hand.
- **The effect of the messages and the discount was not measured.** The data does not show whether they actually keep a customer; only an experiment can.
- **Some data values look implausible** (for example an age of 200). They affect about 0.7 % of the rows and were left unchanged.

## Author

Yavuz Acer — MIS443 Applied AI in Business, İzmir Bakırçay University
