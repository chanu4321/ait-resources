package payments;

/** The bank or card network. We pass our idempotency key on, so it can dedupe too. */
public interface PaymentGateway {
    Receipt charge(String idempotencyKey, String customerId, long amountCents, String currency);
}
