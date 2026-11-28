package payments;

import java.time.Instant;
import java.util.Optional;

/** Where keys live. Every method must be atomic: that is the whole point. */
public interface IdempotencyStore {

    /** Insert the key as STARTED if nobody has it. True only for the one caller that wins. */
    boolean tryClaim(String key, String fingerprint, Instant now);

    Optional<IdempotencyRecord> find(String key);

    /** Take over a STARTED key whose lock is older than staleBefore (its owner probably crashed). */
    boolean takeOver(String key, Instant staleBefore, Instant now);

    /** Mark the key COMPLETED and keep the response to replay. */
    void complete(String key, Receipt response);
}
