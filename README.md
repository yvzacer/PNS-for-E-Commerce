# PNS for E-Commerce — Personalised Notification System

Term project for **MIS443 Applied AI in Business**, İzmir Bakırçay University, Department of Management Information Systems (Fall 2026).

E-commerce companies usually send the same promotion to everyone. This project builds an end-to-end pipeline that turns **one customer record into one ready-to-send retention notification**. It decides who should get a message, through which channel, with how much discount (if any), and then writes the text.

```
customer record ─► churn probability ─► risk tier + segment ─► priority ─► discount + channel ─► message
     (data)          (machine learning)      (fuzzy logic)      (Mamdani)     (fuzzy + rules)    (LLM agent + guardrail)
```

## Three AI techniques, one decision

| Step | Technique | What it does |
|---|---|---|
| Churn prediction | Supervised ML (scikit-learn) | Logistic regression, random forest and gradient boosting are compared. The best model on the validation set scores every customer with a churn probability. |
| Risk tier and segment | Fuzzy sets and operators | Risk is *low / medium / high*. The segments are *discount seeker*, *loyal high-value*, *dormant*, *dissatisfied* and *standard*. They are defined by fuzzy IF–THEN rules whose membership functions come from training-data percentiles. |
| Priority and discount | Two-stage Mamdani inference | FIS-1 combines churn probability and lifetime value into an intervention priority (0–100). FIS-2 combines priority and discount usage into a maximum discount of 0, 5, 10, 15 or 20 %. |
| Message | Generative-AI agent with guardrails | The agent writes the text, then a check verifies it. If the check fails, the text is regenerated once, and after a second failure a safe template is used instead. The agent never decides the discount. |

The fuzzy logic is written from scratch with NumPy, in the same style as the course's Week 8 notebook. The agent follows the "act only inside company rules" idea from Week 3.

## Results (test set, 7,500 customers)

- **Churn model:** gradient boosting, test ROC-AUC **0.928**; recall 0.79 and precision 0.92 for churners. No single column gives a sign of data leakage.
- **Targeting vs. a blanket campaign:**

| Policy | Customers discounted | Discount cost* | Share of discounts that reach churners | Churners reached |
|---|---:|---:|---:|---:|
| Everyone gets 15 % | 7,500 | 135,492 | 28.9 % | 100 % |
| Fuzzy targeting | 1,767 | 26,109 | **87.4 %** | 71.3 % |

\* Assumption: discount % × the customer's average order value, used once.

- **Guardrail:** every message is checked before sending. The check covers the discount cap, the channel length limit (push 120, SMS 160, email 600 characters), forbidden promises, and money hidden in other forms such as "fifteen percent", "$5 off" or "free shipping".

## Repository contents

| Path | Description |
|---|---|
| `Personalised_Notification_System.ipynb` | The whole project, executed with outputs (Parts 1–7) |
| `ecommerce_customer_churn_dataset.csv` | 50,000 customers, 25 columns, target `Churned` (28.9 % churn) |
| `docs/2026-12-06-bildirim-sistemi-tasarim.md` | Design document (in Turkish) |
| `docs/superpowers/plans/2026-12-06-bildirim-sistemi.md` | Implementation plan (in Turkish) |

## How to run

**Google Colab:** upload the notebook and the CSV file, then choose `Runtime → Run all`. It finishes in about a minute on the free CPU runtime.

**Locally:**

```bash
pip install numpy pandas scikit-learn matplotlib jupyter
jupyter notebook Personalised_Notification_System.ipynb
```

**No API key is needed.** Without one, a rule-based `MockLLM` writes the messages, so the notebook always runs. To use a real LLM (Claude Haiku), install the SDK and set your key before starting Jupyter:

```bash
pip install anthropic
export ANTHROPIC_API_KEY=...        # PowerShell: $env:ANTHROPIC_API_KEY="..."
```

## Limitations

- **Channel and offer decisions are rules, not learned.** The dataset has no record of which channel or offer a customer responded to, so in real use these rules should be tuned with A/B tests.
- **Membership functions and rule tables come from expert judgement.** They are anchored on data percentiles. The *dissatisfied* segment uses an OR rule and is broad.
- **The cost comparison does not measure retention.** It does not show whether a discount actually keeps a customer; only an experiment can.

## Author

Yavuz Acer — MIS443 Applied AI in Business, İzmir Bakırçay University
