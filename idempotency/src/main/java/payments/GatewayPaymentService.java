package payments;

/** The plain service: knows how to charge, knows nothing about retries. */
public class GatewayPaymentService implements PaymentService {
    private final PaymentGateway gateway;

    public GatewayPaymentService(PaymentGateway gateway) {
        this.gateway = gateway;
    }

    @Override
    public Receipt charge(ChargeRequest r) {
        return gateway.charge(r.idempotencyKey(), r.customerId(), r.amountCents(), r.currency());
    }
}
