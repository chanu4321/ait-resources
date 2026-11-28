package payments;

import java.time.Clock;
import java.time.Duration;
import java.time.Instant;

/**
 * Decorator: wraps any PaymentService and makes it safe to retry. The inner service stays simple.
 *
 * 1. Claim the key first (atomic). The one winner charges; everyone else looks at the saved record.
 * 2. Same key, different request: reject. Completed: replay the saved receipt. Started: 409, unless the lock is stale.
 * 3. Charge, passing the key downstream, then save the receipt.
 */
public class IdempotentPaymentService implements PaymentService {
    private final PaymentService inner;
    private final IdempotencyStore store;
    private final Clock clock;
    private final Duration lockTimeout;

    public IdempotentPaymentService(PaymentService inner, IdempotencyStore store, Clock clock, Duration lockTimeout) {
        this.inner = inner;
        this.store = store;
        this.clock = clock;
        this.lockTimeout = lockTimeout;
    }

    @Override
    public Receipt charge(ChargeRequest request) {
        String key = request.idempotencyKey();
        String fingerprint = request.fingerprint();
        Instant now = clock.instant();

        if (store.tryClaim(key, fingerprint, now)) {
            return chargeAndSave(request);
        }

        IdempotencyRecord existing = store.find(key)
                .orElseThrow(() -> new IllegalStateException("lost: " + key));

        if (!existing.fingerprint().equals(fingerprint)) {
            throw new KeyReusedException(key);
        }
        if (existing.status() == IdempotencyRecord.Status.COMPLETED) {
            return existing.response();
        }
        if (store.takeOver(key, now.minus(lockTimeout), now)) {
            return chargeAndSave(request);   // owner crashed: resume
        }
        throw new RequestInProgressException(key);
    }

    private Receipt chargeAndSave(ChargeRequest request) {
        Receipt receipt = inner.charge(request);   // same key goes downstream
        store.complete(request.idempotencyKey(), receipt);
        return receipt;
    }
}
