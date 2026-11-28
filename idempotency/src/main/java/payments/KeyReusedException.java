package payments;

/** HTTP 422: same key, different request. A client bug, never a retry. */
public class KeyReusedException extends RuntimeException {
    public KeyReusedException(String key) {
        super("idempotency key " + key + " was already used for a different request");
    }
}
