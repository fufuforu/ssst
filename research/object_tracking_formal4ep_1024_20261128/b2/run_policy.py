"""Execution cadence independent of the checkpointed learning recipe."""


def checkpoint_due(update,total,end_epoch,short,final_only):
    if final_only:return update>=total
    return update%25==0 or (end_epoch and not short) or (short and update>=total)


def validation_due(update,total,end_epoch,short,final_only,interval):
    if short:return False,False
    if final_only:return False,update>=total
    return update%interval==0,end_epoch


def validate_formal_receipts(preflight, short, skip_short_quality_gate=False):
    """GPU correctness stays mandatory; short quality can be waived explicitly."""
    if preflight is None or preflight.get('status') != 'PASSED':
        raise ValueError('Formal training requires passed GPU preflight')
    if not skip_short_quality_gate and (short is None or short.get('status') != 'PASSED'):
        raise ValueError('Formal training requires passed short quality or explicit waiver')
