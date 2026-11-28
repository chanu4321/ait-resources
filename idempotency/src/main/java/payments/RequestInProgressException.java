package payments;

/** HTTP 409: another attempt with this key is running right now. Safe to retry shortly. */
public class RequestInProgressException extends RuntimeException {
    public RequestInProgressException(String key) {
        super("a request with idempotency key " + key + " is already in progress");
    }
}
