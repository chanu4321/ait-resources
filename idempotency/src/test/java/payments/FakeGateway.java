package payments;

import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicInteger;

/** Counts real charges. Like a real gateway, it dedupes on the idempotency key we pass down. */
class FakeGateway implements PaymentGateway {
    final AtomicInteger charges = new AtomicInteger();
    private final Map<String, Receipt> byKey = new ConcurrentHashMap<>();
    private final boolean dedupes;
    private final long delayMillis;

    FakeGateway(boolean dedupes, long delayMillis) {
        this.dedupes = dedupes;
        this.delayMillis = delayMillis;
    }

    @Override
    public Receipt charge(String key, String customerId, long amountCents, String currency) {
        sleep(delayMillis);                  // a slow bank call widens the race window
        if (dedupes) {
            return byKey.computeIfAbsent(key, k -> newCharge(amountCents));
        }
        return newCharge(amountCents);
    }

    private Receipt newCharge(long amountCents) {
        int n = charges.incrementAndGet();
        return new Receipt("pay_" + n, Receipt.Outcome.CHARGED, amountCents);
    }

    static void sleep(long ms) {
        try { Thread.sleep(ms); } catch (InterruptedException e) { Thread.currentThread().interrupt(); }
    }
}
