package payments;

import java.time.Instant;
import java.util.Optional;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicBoolean;

/** For tests and single-process demos. putIfAbsent and compute are atomic, like a unique constraint. */
public class InMemoryIdempotencyStore implements IdempotencyStore {
    private final ConcurrentHashMap<String, IdempotencyRecord> records = new ConcurrentHashMap<>();

    @Override
    public boolean tryClaim(String key, String fingerprint, Instant now) {
        var fresh = new IdempotencyRecord(key, fingerprint, IdempotencyRecord.Status.STARTED, null, now);
        return records.putIfAbsent(key, fresh) == null;
    }

    @Override
    public Optional<IdempotencyRecord> find(String key) {
        return Optional.ofNullable(records.get(key));
    }

    @Override
    public boolean takeOver(String key, Instant staleBefore, Instant now) {
        AtomicBoolean won = new AtomicBoolean(false);
        records.computeIfPresent(key, (k, r) -> {
            if (r.status() == IdempotencyRecord.Status.STARTED && r.lockedAt().isBefore(staleBefore)) {
                won.set(true);
                return new IdempotencyRecord(k, r.fingerprint(), r.status(), null, now);
            }
            return r;
        });
        return won.get();
    }

    @Override
    public void complete(String key, Receipt response) {
        records.computeIfPresent(key, (k, r) ->
                new IdempotencyRecord(k, r.fingerprint(), IdempotencyRecord.Status.COMPLETED, response, r.lockedAt()));
    }
}
