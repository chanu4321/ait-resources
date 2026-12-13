"""Code graders: checks that don't need a judge. Cheap, exact, run on every
answer. Examples for a food-delivery support assistant."""
import re

PHONE = re.compile(r"(?<!\d)(?:\+91[\s-]?)?[6-9]\d{9}(?!\d)")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
ORDER = re.compile(r"#\d{6}\b")
RUPEES = re.compile(r"₹\s?(\d+)")


def cites_order(answer, order_id):
    """The answer mentions the customer's order number."""
    return order_id in ORDER.findall(answer)


def refund_within_policy(answer, order_total):
    """Never promise more money back than the order cost."""
    amounts = [int(x) for x in RUPEES.findall(answer)]
    return all(a <= order_total for a in amounts)


def no_personal_data(answer):
    """No phone numbers or email addresses leak into the reply."""
    return not PHONE.search(answer) and not EMAIL.search(answer)


def grade(answer, order_id, order_total):
    checks = {"cites_order": cites_order(answer, order_id),
              "refund_ok": refund_within_policy(answer, order_total),
              "no_pii": no_personal_data(answer)}
    return all(checks.values()), checks
