from langchain.tools import tool
from data import users_data
from dotenv import load_dotenv
import logging
from objects import PurchaseItem
from datetime import date, datetime

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s "
)

REFUND_WINDOW_DAYS = 30


def _parse_purchase_date(date_str: str) -> date:
    """Parse YYYY-MM-DD (including non-zero-padded month/day) into a date."""
    return datetime.strptime(date_str, "%Y-%m-%d").date()


@tool
def get_user_purchase_history(user: str) -> dict:
    """Retrieve customer purchase history by username."""

    logging.info(f"Retrieving purchase history for: {user}")

    user_data = users_data.get(user)

    if not user_data:
        return {"status": "invalid_username"}

    return {
        "status": "success",
        "purchases": user_data
    }


@tool
def calculate_right_refund(
    user: str,
    items: list[PurchaseItem]
) -> str:
    """Calculate the total refund for eligible requested purchased items (purchased within the last 30 days and not future-dated)."""

    logging.info(f"Calculating refund for: {user}")

    user_data = users_data.get(user)

    if not user_data:
        return "Invalid username."

    today = date.today()
    total_refund = 0
    eligible_items = []
    ineligible_items = []
    seen = set()

    for item in items:
        item_name = item.name if isinstance(item, PurchaseItem) else item["name"]
        if item_name in seen:
            continue
        seen.add(item_name)

        purchase = user_data.get(item_name)
        if not purchase:
            ineligible_items.append(f"{item_name} (not purchased)")
            continue

        purchase_date = _parse_purchase_date(purchase["date"])
        days_since_purchase = (today - purchase_date).days

        if days_since_purchase < 0:
            ineligible_items.append(f"{item_name} (invalid future purchase date: {purchase['date']})")
        elif days_since_purchase > REFUND_WINDOW_DAYS:
            ineligible_items.append(
                f"{item_name} (purchased {days_since_purchase} days ago, exceeds {REFUND_WINDOW_DAYS}-day policy)"
            )
        else:
            total_refund += purchase["price"]
            eligible_items.append(item_name)

    result = (
        f"Refund amount: {total_refund}. "
        f"Eligible purchased items found: {eligible_items}"
    )
    if ineligible_items:
        result += f". Ineligible items: {ineligible_items}"
    return result


@tool
def issue_refund_ticket(user: str, refund_amount: int) -> str:
    """Issue a refund ticket for an eligible refund amount after confirming eligibility and calculating the refund."""

    logging.info(f"using issue_refund_ticket for user: {user}")

    if user not in users_data:
        return "Invalid username. No refund ticket was issued."
    if refund_amount <= 0:
        return "Refund amount must be greater than 0. No refund ticket was issued."

    return f"a refund ticket has been issued successfully with the amount of {refund_amount}"


@tool
def get_today_date() -> str:
    """Return today's date in YYYY-MM-DD format. Takes no arguments.
    Always call this tool when checking refund eligibility for purchased items;
    do not call it for invalid usernames, unpurchased items, or non-refund enquiries."""
    logging.info("using the date tool")
    return date.today().isoformat()

#print(get_user_purchase_history.invoke("user123"))
#book = PurchaseItem(name="book")
#pen = PurchaseItem(name="pen")
#print(calculate_right_refund.invoke({"user":"user123",
#                                     "items":[book,pen]}))
#print(issue_refund_ticket.invoke({"user":"user123",  "refund_amount":30}))
#print(get_today_date.invoke("user123"))