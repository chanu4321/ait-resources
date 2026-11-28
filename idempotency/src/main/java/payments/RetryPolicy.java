package payments;

import java.time.Duration;
import java.util.Random;

/**
 * Client side of a 409: retry with the SAME key, waiting longer each time,
 * with random jitter so a thousand phones don't retry in the same second.
 */
public final class RetryPolicy {
    private final Duration base;
    private final double factor;
    private final Random random;

    public RetryPolicy(Duration base, double factor, Random random) {
        this.base = base;
        this.factor = factor;
        this.random = random;
    }

    /** Wait before retry n (1, 2, 3...): base * factor^(n-1) * 0.5-1.5. */
    public Duration delay(int n) {
        double growth = base.toMillis() * Math.pow(factor, n - 1);
        double jitter = 0.5 + random.nextDouble();
        return Duration.ofMillis(Math.round(growth * jitter));
    }
}
