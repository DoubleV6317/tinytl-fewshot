"""Official lite-residual reset with paired CPU RNG and backbone/head checks."""
from depth_common import sha1_tensors

def backbone_sha1(net, frozen_only=False):
    return sha1_tensors(p for n,p in sorted(net.named_parameters())
                       if '.lite_residual.' not in n and not n.startswith('classifier.')
                       and (not frozen_only or not p.requires_grad))

def lite_sha1(net):
    return sha1_tensors(p for n,p in sorted(net.named_parameters()) if '.lite_residual.' in n)

def initialize_lite(net, mode, seed):
    import torch
    from ofa.utils import init_models
    from tinytl.model import LiteResidualModule
    assert mode in ('pretrained','reinit')
    before_backbone=backbone_sha1(net)
    before_head=sha1_tensors(net.classifier.parameters())
    before_lite=lite_sha1(net)
    before_rng=torch.get_rng_state().clone()
    modules=[m for m in net.modules() if isinstance(m,LiteResidualModule)]
    assert len(modules)==19,len(modules)
    reset_seed=170000+seed
    if mode=='reinit':
        # Match official --random_init_lite_residual: He initialization followed
        # by zero final normalization scale. Keep classifier and global RNG fixed.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(reset_seed)
            with torch.no_grad():
                for m in modules:
                    init_models(m.lite_residual)
                    m.lite_residual.final_bn.weight.zero_()
        assert all(torch.count_nonzero(m.lite_residual.final_bn.weight).item()==0 for m in modules)
    after_lite=lite_sha1(net)
    assert torch.equal(torch.get_rng_state(),before_rng),'Reset must preserve CPU RNG'
    assert before_backbone==backbone_sha1(net),'Backbone changed during adapter reset'
    assert before_head==sha1_tensors(net.classifier.parameters()),'Classifier changed during reset'
    assert (before_lite!=after_lite) if mode=='reinit' else (before_lite==after_lite)
    return dict(mode=mode,reset_seed=reset_seed if mode=='reinit' else None,
                lite_module_count=len(modules),lite_init_sha1=after_lite,
                backbone_init_sha1=before_backbone,head_init_sha1=before_head,
                official_reset='init_models(lite_residual); final_bn.weight.zero_()',
                global_cpu_rng_preserved=True)
