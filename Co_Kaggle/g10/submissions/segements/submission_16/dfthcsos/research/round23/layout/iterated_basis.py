"""Rebase FeMoCo lookup outputs iteratively in the current mixed basis."""
import os
import bounded_mixed as bm

STEP=bm.bounded

def refine(table,low,order,passes=4):
    assert passes>=1
    t,ops,r=STEP(table,low,order)
    ops=list(ops)
    receipt=dict(r)
    first_cost=r["trace"][-1]["mixed_toffoli"] if r["trace"] else 0
    history=[first_cost]
    current=first_cost
    for _ in range(1,passes):
        nxt,more,info=STEP(t,low,order)
        assert info["mixed_dimension"]==r["mixed_dimension"]
        fee=info["trace"][-1]["mixed_toffoli"] if info["trace"] else 0
        # The existing basis is always in the offer, so reject any inconsistent
        # count; retain the earlier exact output transform on ties.
        assert fee<=current
        history.append(fee)
        if fee==current:break
        t=nxt
        ops.extend(more)
        current=fee
        receipt["chosen_ranks"]=info["chosen_ranks"]
        receipt["new_basis_CX"]+=info["new_basis_CX"]
        receipt["trace"]=receipt["trace"]+[dict(order=order,
            offered=info["trace"][-1]["offered"],mixed_toffoli=fee)]
    receipt["mixed_fee_after_each_pass"]=history
    return t,ops,receipt

if __name__=="__main__":
    passes=int(os.environ.get("FEMOCO_BASIS_PASSES","4"))
    bm.bounded=lambda table,l,order:refine(table,l,order,passes)
    bm.main()
