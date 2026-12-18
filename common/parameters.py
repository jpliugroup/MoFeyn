"""Single field specification used by the offline editor and the job validator."""
from pathlib import Path
import math
from common.models.angles import LATTICE
from .basis import layer_count, validate_filling

ROOT = Path(__file__).resolve().parent
ANGLES = sorted(LATTICE)
ROUTES = {'hf':['hf'], 'hf-gw':['hf','gw'], 'hf-rpa':['hf','rpa'],
          'hf-gw-rpa':['hf','gw','rpa'], 'hf-bse':['hf','bse'], 'hf-gw-bse':['hf','gw','bse']}

def field(label, default, lo=None, hi=None, choices=None):
    return dict(label=label, default=default, integer=type(default) is int, lo=lo, hi=hi, choices=choices)

SCHEMA = {
    'model': {
        'theta': field('转角 θ (°)', .77, choices=ANGLES),
        'layers': field('石墨烯层数 N', 3, 1),
        'nD': field('平面波截断 nD', 3, 1, 21),
        'nk': field('动量网格 nk', 6, 1),
        'nu': field('相对电中性点填充 ν（电子 / 超胞）', 1.),
        'eps_r': field('介电常数 εᵣ', 6.0),
        'Dfield': field('位移场 D (V/Å)', .09),
        'hbn': field('hBN 构型', 0, choices=[-1,0,1,2,3,4]),
        'rg': field('RG 修正', 1, choices=[0,1]),
        'center': field('中心化 k 网格', 1, choices=[0,1]),
    },
    'hf': {
        'ispin': field('自旋初态', 1, choices=[0,1]),
        'iv': field('谷初态', 3, choices=[0,1,2,3]),
        'isub': field('子晶格初态', 3, choices=[0,1,2,3]),
        'Nmax': field('最大迭代次数', 80, 3),
        'convthr': field('能量阈值 (eV)', 1e-6),
        'mixing': field('初始混合系数', .7, 0, 1),
        'observables': field('原版能带与陈数后处理', True),
    },
    'gw': {
        'method': field('自能方法', 'MPA', choices=['MPA','CD']),
        'nQP': field('从 D/2 起的修正带数', 2, 1),
        'withZ': field('Z 线性化', True),
        'Nmax_sc': field('准粒子最大迭代次数', 60, 1),
        'mixing_sc': field('准粒子混合系数', .7, 0, 1),
        'ds': field('屏蔽长度 (Å)', 400.0),
        'npole': field('MPA 极点数', 2, choices=[1,2,3,4,6,8,10,12]),
        'delta': field('格林函数展宽 (eV)', 5e-4),
        'delta_self': field('自能展宽 (eV)', 5e-4),
        'w_max_factor': field('频率上限倍数', 1.2),
        'wp_factor': field('极点频率倍数', .5),
        'eta_g': field('CD 正则化 η (eV)', .001),
        'frequency_split': field('虚频分界 (eV)', 2.0),
        'n_main': field('主区积分点', 64, 1),
        'n_tail': field('尾区积分点', 32, 1),
        'scale': field('解析减除尺度', .1),
        'near_width': field('近通道宽度 (eV)', .015),
        'layer_quadrature': field('层间积分阶数', 16, 1),
        'domega': field('Z 差分步长 (eV)', .001),
    },
    'rpa': {
        'n_point': field('虚频每半轴积分点数 n', 16, 1),
        'replace': field('替换带数（0 为全部 GW 修正带）', 0, 0),
    },
    'bse': {
        'valence': field('每扇区价带数', 1, 0),
        'conduction': field('每扇区导带数', 2, 1),
        'channel': field('通道', 'offdiag', choices=['offdiag','charge']),
        'auto': field('按占据自动选择扇区', False),
        'initial': field('初始扇区', 3, choices=[0,1,2,3]),
        'final': field('末态扇区', 1, choices=[0,1,2,3]),
        'full_density': field('同时保留 X 与 Y 分支', True),
        'exchange': field('Fock 变分', True),
        'direct': field('Hartree 变分（电荷通道）', False),
        'q': field('动量采样', 'gamma', choices=['gamma','x','all']),
        'modes': field('Arnoldi 模式数', 6, 1, 9),
        'maxiter': field('Arnoldi 最大步数', 160, 7),
        'tol': field('Arnoldi 阈值 (eV)', 1e-8),
        'group_size': field('MPI 分组大小（0 为全组）', 0, 0),
        'slices': field('本地 CSR 分片', 1, 1),
        'save_csr': field('保存本地 CSR', False),
    }
}
# The external branch requires every geometry field explicitly.
EXTERNAL = {
    'kind': field('基底', 'plane-wave', choices=['plane-wave']),
    **{k:SCHEMA['model'][k] for k in ('layers','nD','nk','center','eps_r')},
    'nu': field('相对电中性点填充 ν（电子 / 超胞）', 0.),
    'spacing': field('层间距 (Å)', 3.35),
    'screening': field('HF / RPA / TDHF 屏蔽长度 (Å)', 400.),
    **{f'b{i}{a}':field(f'b{i}{a} (Å⁻¹)', 0.) for i in (1,2) for a in 'xy'},
    'matrix': field('文件名','H0.npy',choices=['H0.npy','H0.npz']),
    'sha256': field('H₀ SHA-256', ''),
}
EXTERNAL['layers'] = field('总层数 N',2,1)

STACKS = ['ABC','CBA','ABA','BAB']
TWISTED = {
    'kind': field('模型','tmg',choices=['tmg']),
    'M': field('下方 M 层',1,1),
    'N': field('上方 N 层',1,1),
    'stackM': field('下方堆垛','ABC',choices=STACKS),
    'stackN': field('上方堆垛','ABC',choices=STACKS),
    'theta': field('扭角 θ (°)',1.1,0,30),
    'a': field('晶格常数 a (Å)',2.46),
    'hbar_v': field('ℏvF (eV·Å)',6.582119569),
    'bias': field('顶层减底层电势能 (eV)',0.),
    'wAA': field('同子晶格 wAA (eV)',.088,0),
    'wAB': field('异子晶格 wAB (eV)',.110,0),
    'gamma1': field('垂直跃迁 γ₁ (eV)',.34,0),
    'hbar_v3': field('斜跃迁 ℏv₃ (eV·Å)',0.),
    'hbar_v4': field('斜跃迁 ℏv₄ (eV·Å)',0.),
    'nD': field('平面波截断 nD',3,3,21),
    **{k:EXTERNAL[k] for k in ('nk','center','eps_r','nu','spacing','screening')},
}


TWISTED_STEPS = 160


def twisted_example(M=1,N=1):
    cfg = example()
    cfg['model'] = {k:f['default'] for k,f in TWISTED.items()}
    cfg['model'].update(M=M,N=N)
    cfg['hf'].update(observables=False,Nmax=TWISTED_STEPS)
    return cfg


CD = list(SCHEMA['gw'])[11:]
MPA = list(SCHEMA['gw'])[6:11]
POSITIVE = ['a','hbar_v','theta','spacing','screening','eps_r','convthr','mixing','mixing_sc','ds','tol',*CD,*MPA]

def example():
    return dict(route='hf', **{s:{k:f['default'] for k,f in fields.items()} for s,fields in SCHEMA.items()})

def validate(cfg, *, check_gw=True):
    if not isinstance(cfg,dict) or set(cfg) != set(SCHEMA)|{'route'} or not isinstance(cfg['route'], str) or cfg['route'] not in ROUTES:
        raise ValueError('Expected route, model, hf, gw, rpa and bse')
    m = cfg['model']
    external = isinstance(m, dict) and m.get('kind') == 'plane-wave'
    twisted = isinstance(m,dict) and m.get('kind') == 'tmg'
    for section, fields in SCHEMA.items():
        if external and section == 'model':
            fields = EXTERNAL
        if twisted and section == 'model':
            fields = TWISTED
        values = cfg[section]
        if section == 'model' and isinstance(values,dict) and not twisted:
            if 'bias' in values:
                fields = dict(fields,bias=TWISTED['bias'])
                if values.get('layers') == 1 and values['bias'] != 0:
                    raise ValueError('Single layer requires zero bias')
            fallback = {'matrix':'H0.npy'} if external else {'nu':1., 'Dfield':0.}
            values = {**fallback, **values}
        if section=='hf' and isinstance(values,dict) and 'Dfield' in values:
            if twisted or 'Dfield' in m:
                raise ValueError('RMG layer electrostatics requires a single Dfield in HF')
            fields = dict(fields, Dfield=SCHEMA['model']['Dfield'])
        if not isinstance(values,dict) or set(values) != set(fields):
            raise ValueError(f'{section}: check missing or unknown fields')
        for k,f in fields.items():
            v = values[k]
            typ = type(f['default'])
            if typ == float:
                if type(v) not in (int,float) or not math.isfinite(v):
                    raise ValueError(k)
            elif type(v) != typ:
                raise ValueError(k)
            if (f['choices'] and v not in f['choices'] or
                f['lo'] is not None and v < f['lo'] or f['hi'] is not None and v > f['hi'] or
                k in POSITIVE and v <= 0):
                raise ValueError(k)
    stages = ROUTES[cfg['route']]
    m,g,b = cfg['model'],cfg['gw'],cfg['bse']
    half = layer_count(m)*m['nD']**2
    if external:
        import re
        if not re.fullmatch('[0-9a-f]{64}',m['sha256']):
            raise ValueError('Provide the SHA-256 digest of the H0 file')
        det = m['b1x']*m['b2y']-m['b1y']*m['b2x']
        if not math.isfinite(det) or det == 0:
            raise ValueError('Independent reciprocal vectors required')
    if (external or twisted) and cfg['hf']['observables']:
        raise ValueError('Disable the RMG-only band path and magnetization for this model')
    validate_filling(m)
    if m['nD'] % 2 == 0:
        raise ValueError('nD must be odd for the G+Q map')
    if cfg['hf']['observables'] and (m['nk']%6 or not m['center']):
        raise ValueError('Original band path requires centered nk divisible by 6. Disable observables for other grids.')
    if check_gw and 'gw' in stages and (g['nQP']>4*half or (g['method']=='MPA' and m['nk']==1)):
        raise ValueError('Invalid QP count or single-point MPA grid')
    if check_gw and cfg['route']=='hf-gw-rpa' and cfg['rpa']['replace']>g['nQP']:
        raise ValueError('RPA can only replace updated QP bands')
    if cfg['route']=='hf-bse':
        if m['nk']==21 or max(b['valence'],b['conduction'])>half or (m['nD']==1 and b['q']!='gamma'):
            raise ValueError('TDHF requires a square grid, valid sector window and enough G shifts')
        if b['channel']=='offdiag' and (b['direct'] or (not b['auto'] and b['initial']==b['final'])):
            raise ValueError('Off-diagonal sectors must differ and have no direct Hartree term')
        if b['maxiter'] < b['modes']+3:
            raise ValueError('Insufficient Arnoldi steps')
    return stages
