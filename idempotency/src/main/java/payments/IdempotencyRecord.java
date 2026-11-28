package payments;

import java.time.Instant;

public record IdempotencyRecord(String key, String fingerprint, Status status, Receipt response, Instant lockedAt) {
    public enum Status { STARTED, COMPLETED }
}
