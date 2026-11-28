package payments;

import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.atomic.AtomicBoolean;

/** Plain-Java tests, no framework: run with `java payments.IdempotencyTests`. */
public class IdempotencyTests {
    static int failed = 0;

    public static void main(String[] args) throws Exception {
        naiveVersionDoubleChargesUnderConcurrentRetries();
        sequentialRetryReplaysTheSameReceipt();
        concurrentRetriesChargeExactlyOnce();
        sameKeyDifferentAmountIsRejected();
        crashAfterChargeIsRecoveredWithoutASecondCharge();
        clientBacksOffWithJitter();
        System.out.println(failed == 0 ? "ALL PASSED" : failed + " FAILED");
        System.exit(failed == 0 ? 0 : 1);
    }

    static ChargeRequest req(String key, long cents) {
        return new ChargeRequest(key, "cus_42", cents, "USD");
    }

    static void check(String name, boolean ok, String detail) {
        System.out.println((ok ? "PASS " : "FAIL ") + name + (detail.isEmpty() ? "" : "  (" + detail + ")"));
        if (!ok) failed++;
    }

    /** Fires `threads` identical retries at the same instant and returns how many succeeded. */
    static int fireTogether(PaymentService service, ChargeRequest r, int threads) throws Exception {
        ExecutorService pool = Executors.newFixedThreadPool(threads);
        CountDownLatch start = new CountDownLatch(1);
        List<Future<Receipt>> results = new ArrayList<>();
        for (int i = 0; i < threads; i++) {
            results.add(pool.submit(() -> { start.await(); return service.charge(r); }));
        }
        start.countDown();
        int ok = 0;
        for (Future<Receipt> f : results) {
            try { f.get(); ok++; } catch (Exception e) { /* 409 in progress: the client retries later */ }
        }
        pool.shutdown();
        return ok;
    }

    static void naiveVersionDoubleChargesUnderConcurrentRetries() throws Exception {
        FakeGateway bank = new FakeGateway(false, 50);
        PaymentService naive = new NaiveIdempotentPaymentService(new GatewayPaymentService(bank));
        fireTogether(naive, req("key-naive", 2000), 8);
        // This one is SUPPOSED to show the bug: more than one charge.
        check("naive version double-charges (the bug we fix)", bank.charges.get() > 1, bank.charges.get() + " charges for one payment");
    }

    static void sequentialRetryReplaysTheSameReceipt() {
        FakeGateway bank = new FakeGateway(false, 0);
        PaymentService service = new IdempotentPaymentService(new GatewayPaymentService(bank),
                new InMemoryIdempotencyStore(), new MutableClock(), Duration.ofSeconds(30));
        Receipt first = service.charge(req("key-1", 2000));
        Receipt retry = service.charge(req("key-1", 2000));
        check("sequential retry replays the same receipt", first.equals(retry) && bank.charges.get() == 1,
                bank.charges.get() + " charge(s)");
    }

    static void concurrentRetriesChargeExactlyOnce() throws Exception {
        FakeGateway bank = new FakeGateway(false, 50);   // even a gateway that does NOT dedupe
        PaymentService service = new IdempotentPaymentService(new GatewayPaymentService(bank),
                new InMemoryIdempotencyStore(), new MutableClock(), Duration.ofSeconds(30));
        int ok = fireTogether(service, req("key-2", 2000), 8);
        check("8 simultaneous retries charge exactly once", bank.charges.get() == 1,
                bank.charges.get() + " charge(s), " + ok + " got a receipt, " + (8 - ok) + " got 409");
    }

    static void sameKeyDifferentAmountIsRejected() {
        FakeGateway bank = new FakeGateway(false, 0);
        PaymentService service = new IdempotentPaymentService(new GatewayPaymentService(bank),
                new InMemoryIdempotencyStore(), new MutableClock(), Duration.ofSeconds(30));
        service.charge(req("key-3", 2000));
        boolean rejected = false;
        try { service.charge(req("key-3", 9900)); } catch (KeyReusedException e) { rejected = true; }
        check("same key with a different amount is rejected", rejected && bank.charges.get() == 1, "");
    }

    static void crashAfterChargeIsRecoveredWithoutASecondCharge() {
        FakeGateway bank = new FakeGateway(true, 0);     // the gateway dedupes on our key
        MutableClock clock = new MutableClock();
        AtomicBoolean crashOnce = new AtomicBoolean(true);
        PaymentService crashing = r -> {
            Receipt receipt = new GatewayPaymentService(bank).charge(r);
            if (crashOnce.getAndSet(false)) throw new RuntimeException("server died after the bank charged");
            return receipt;
        };
        PaymentService service = new IdempotentPaymentService(crashing, new InMemoryIdempotencyStore(), clock, Duration.ofSeconds(30));

        try { service.charge(req("key-4", 2000)); } catch (RuntimeException expected) { }

        boolean blocked = false;
        try { service.charge(req("key-4", 2000)); } catch (RequestInProgressException e) { blocked = true; }

        clock.advance(Duration.ofSeconds(31));           // lock is now stale: the retry takes over
        Receipt recovered = service.charge(req("key-4", 2000));
        Receipt replay = service.charge(req("key-4", 2000));
        check("crash after the charge: early retry gets 409", blocked, "");
        check("crash after the charge: later retry recovers with ONE charge",
                bank.charges.get() == 1 && recovered.equals(replay), bank.charges.get() + " charge(s), receipt " + recovered.paymentId());
    }

    static void clientBacksOffWithJitter() {
        RetryPolicy policy =
                new RetryPolicy(Duration.ofMillis(500), 2.0, new java.util.Random(7));
        StringBuilder waits = new StringBuilder();
        boolean inRange = true;
        for (int n = 1; n <= 4; n++) {
            long ms = policy.delay(n).toMillis();
            double mid = 500 * Math.pow(2, n - 1);
            inRange &= ms >= 0.5 * mid && ms <= 1.5 * mid;
            waits.append(n == 1 ? "" : ", ").append(ms / 1000.0).append(" s");
        }
        check("client backs off: each wait doubles, plus jitter", inRange,
                "waits " + waits);
    }
}
