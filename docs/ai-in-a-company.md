# Adding AI to a company

A practical method that starts from three things the company already has: its **process**, its **recovery needs** and its **skills**. This project is the example.

## 1. Start from the process

Choose one decision that people repeat often and that leaves data behind.

| Question | Example: customer churn |
|---|---|
| Which decision? | Which customers should we call this week? |
| Who decides today? | Customer service |
| What data exists? | Contract, services, monthly price |
| What does AI add? | A list sorted by risk |
| Who has the last word? | A person. The model never contacts or refuses a customer |
| How do we know it works? | Fewer customers leave than in a similar group that was not called |

Stop if there is no clear owner, no usable data or no way to measure success.

## 2. Decide how fast it must recover

- **RTO (Recovery Time Objective):** the longest time the service may be down.
- **RPO (Recovery Point Objective):** how much recent data the company can afford to lose.

Ask the business, not the technical team: "What happens if this stops for an hour? For a day?"

| Use | Example RTO | What it requires |
|---|---|---|
| Weekly call list | 1 day | One copy and a restart guide |
| Help during a customer call | 5 minutes | Two copies, alerts |
| Decision inside an online payment | Seconds | Several locations, someone on call |

These are examples. Each company sets its own numbers.

**Always keep a way to work without AI.** If the churn API stops, customer service sorts customers by contract end date.

In this project, the target was 60 seconds. The test measured 0 failed calls after losing one copy, and 8.8 seconds after losing both. It covers lost copies only, not a lost server, cluster or region. The model is built from the code and data in this repository, so it can be rebuilt.

## 3. Match the work to the company's skills

| Work | Who often has the skill already | What to add |
|---|---|---|
| Choose the problem, judge results | Business team | Reading model results |
| Prepare the data | Data analysts, SQL users | Python and data checks |
| Train and compare models | Analysts or developers | scikit-learn, MLflow |
| Build the API | Developers | FastAPI |
| Deploy and monitor | DevOps or system administrators | Watching model quality |
| Privacy and fairness | Legal or privacy officer | Reviewing AI projects |

If a skill is missing: train someone when the need is permanent, hire help when it is temporary, and buy a product when the problem is common.

## 4. Go step by step

1. **Choose** one decision and its owner.
2. **Test** a simple model on old data. Compare it with what people do today.
3. **Run beside** the current process. The model predicts, but nobody acts on it yet.
4. **Start small** with one team, and measure.
5. **Expand or stop.** Agree on the condition for stopping before you begin.

## 5. Watch it after launch

- **Is it running?** Errors, response time, outages
- **Is it still right?** Compare predictions with what customers really did
- **Has the world changed?** New prices or services mean the model must be trained again
- **Is it fair?** Compare mistakes between customer groups

In Canada, check the privacy law that applies before using personal data, such as PIPEDA or Quebec's Law 25.
