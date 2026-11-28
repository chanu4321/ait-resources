package payments;

import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

/** The version everyone writes first: check, then act. Kept here to show how it breaks. */
public class NaiveIdempotentPaymentService implements PaymentService {
    private final PaymentService inner;
    private final Map<String, Receipt> seen = new ConcurrentHashMap<>();

    public NaiveIdempotentPaymentService(PaymentService inner) {
        this.inner = inner;
    }

    @Override
    public Receipt charge(ChargeRequest request) {
        Receipt saved = seen.get(request.idempotencyKey());   // 1. seen this key?
        if (saved != null) {
            return saved;                                       // 2. yes: replay
        }
        Receipt receipt = inner.charge(request);                // 3. no: charge
        seen.put(request.idempotencyKey(), receipt);            // 4. remember
        return receipt;
    }
}
