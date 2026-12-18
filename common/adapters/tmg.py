"""TBG and M+N graphene use one continuum provider and the common solver."""
from common.models.twisted import geometry
from .shared import MODULE, branch, inputs, plan, continuum, resources, check_ranks, metrics, check_grid


def describe(cfg):
    if cfg['model'].get('kind') != 'tmg':
        raise ValueError('Expected twisted graphene settings')
    plan(cfg)
    return continuum(cfg,'tmg',geometry(cfg['model'])[1])
