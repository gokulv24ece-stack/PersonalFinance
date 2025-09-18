import math
from dataclasses import dataclass, asdict
from typing import List, Dict

@dataclass
class Debt:
    name: str
    balance: float
    apr: float         # annual percentage rate (e.g., 18 for 18%)
    min_payment: float

def format_currency(x, cur="$"):
    return f"{cur}{x:,.2f}"

def budget_breakdown(net_income: float, essentials: float, wants: float, savings: float):
    perc_income = lambda x: (x / net_income * 100) if net_income else 0
    return {
        "net_income": net_income,
        "essentials": (essentials, perc_income(essentials)),
        "wants": (wants, perc_income(wants)),
        "savings": (savings, perc_income(savings)),
    }

def emergency_fund_goal(monthly_expenses: float, months: int = 6):
    return monthly_expenses * months

def simulate_compound(start: float, monthly_add: float, annual_rate_pct: float, years: float):
    r = annual_rate_pct / 100.0
    months = int(round(years * 12))
    bal = start
    monthly_rate = (1 + r)**(1/12) - 1
    history = []
    for m in range(months):
        bal = bal * (1 + monthly_rate) + monthly_add
        if m % 12 == 11 or m == months-1:
            history.append((m+1, bal))
    return bal, history

def debt_payoff_plan(debts: List[Debt], extra_monthly: float, method="avalanche"):
    # copy debts
    ds = [Debt(d.name, d.balance, d.apr, d.min_payment) for d in debts]
    month = 0
    log = []
    while any(d.balance > 0.01 for d in ds) and month < 600:  # cap 50 years safeguard
        month += 1
        # pay minimums
        for d in ds:
            if d.balance <= 0: 
                continue
            # interest
            monthly_interest = d.balance * (d.apr/100)/12
            d.balance += monthly_interest
            pay = min(d.min_payment, d.balance)
            d.balance -= pay
        # allocate extra using method
        remaining_extra = extra_monthly
        while remaining_extra > 0.005 and any(d.balance > 0.01 for d in ds):
            # choose target debt
            choices = [d for d in ds if d.balance > 0.01]
            if method == "avalanche":
                choices.sort(key=lambda x: -x.apr)  # highest apr first
            else:
                choices.sort(key=lambda x: x.balance)  # smallest balance first (snowball)
            target = choices[0]
            p = min(remaining_extra, target.balance)
            target.balance -= p
            remaining_extra -= p
        # snapshot
        log.append((month, sum(max(0,d.balance) for d in ds)))
    return log, month

def run_interactive():
    print("Personal Finance Summary Tool\n(You can edit example_responses in the script to skip input.)\n")
    cur = input("Currency symbol (e.g. ₹ or $): ").strip() or "₹"
    net_income = float(input("Monthly net income (after tax): ").strip())
    essentials = float(input("Monthly fixed/essential expenses total: ").strip())
    wants = float(input("Monthly variable/wants expenses total: ").strip())
    savings = float(input("Monthly savings/investments current total: ").strip())
    emergency_balance = float(input("Current emergency fund balance: ").strip())
    # debts
    debts = []
    print("\nEnter debts — when finished type blank name\n")
    while True:
        name = input("Debt name (or ENTER to finish): ").strip()
        if name == "":
            break
        balance = float(input("  Balance: ").strip())
        apr = float(input("  APR (annual %, e.g. 18): ").strip())
        min_p = float(input("  Minimum monthly payment: ").strip())
        debts.append(Debt(name, balance, apr, min_p))
    extra = float(input("Extra monthly available to allocate (debt or extra savings): ").strip() or 0)
    risk = input("Risk tolerance (Low/Medium/High): ").strip() or "Medium"
    # Analysis
    b = budget_breakdown(net_income, essentials, wants, savings)
    monthly_expenses = essentials + wants
    emergency_goal_3 = emergency_fund_goal(monthly_expenses, 3)
    emergency_goal_6 = emergency_fund_goal(monthly_expenses, 6)
    print("\n--- Summary ---")
    print(f"Net income: {format_currency(b['net_income'], cur)}")
    print(f"Essentials: {format_currency(b['essentials'][0], cur)} ({b['essentials'][1]:.1f}%)")
    print(f"Wants:      {format_currency(b['wants'][0], cur)} ({b['wants'][1]:.1f}%)")
    print(f"Savings:    {format_currency(b['savings'][0], cur)} ({b['savings'][1]:.1f}%)")
    print(f"\nEmergency fund current: {format_currency(emergency_balance, cur)}")
    print(f"Emergency fund goal (3 mo): {format_currency(emergency_goal_3, cur)}")
    print(f"Emergency fund goal (6 mo): {format_currency(emergency_goal_6, cur)}")
    # Simple projection: assume savings invested monthly with a conservative 6% p.a.
    projection_years = float(input("\nProjection horizon (years) for savings/investments: ").strip() or 5)
    annual_rate = float(input("Projection annual rate (%) to use (suggest 6-8 for planning): ").strip() or 6.0)
    start_balance = float(input("Current investable balance (all accounts combined): ").strip() or 0.0)
    monthly_contrib = savings
    final_bal, hist = simulate_compound(start_balance, monthly_contrib, annual_rate, projection_years)
    print(f"\nProjection at {annual_rate}% p.a. over {projection_years} years: {format_currency(final_bal, cur)}")
    # debts plan
    if debts:
        choice = input("Debt payoff method: avalanche or snowball (default avalanche): ").strip().lower() or "avalanche"
        log, months = debt_payoff_plan(debts, extra, method=choice)
        print(f"\nEstimated months to eliminate debts (using {choice}): {months}")
    print("\nRecommendations (rules-of-thumb used):")
    print("- Emergency fund: aim for 3–6 months of living expenses. See official guidance.")
    print("- Budget rule-of-thumb: 50% needs / 30% wants / 20% savings (adjust to situation).")
    print("- For long-term projections we used your chosen annual rate; historically equities averaged ~10% nominal but use conservative 6–8% for planning.")
    print("\nDone.")
    
if __name__ == '__main__':
    run_interactive()