package payments;

/** What the client gets back. Saved as-is so a retry gets exactly the same answer. */
public record Receipt(String paymentId, Outcome outcome, long amountCents) {
    public enum Outcome { CHARGED, DECLINED }
}
