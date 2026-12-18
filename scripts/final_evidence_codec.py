from collections import OrderedDict

from qnai.final_model import FinalSnapshot,FinalPredictor,digest
from qnli_v3.model import Records,BuilderConfig,LayoutSpec,build_snapshot


_TREE_CACHE=OrderedDict()
_RECORD_CACHE={}


def pack_raw_snapshot(raw,records,trees):
    if set(raw)!={'format','tree','guard','specialization','narrow','models','snapshot_hash'} or raw['format']!='qnai.final_snapshot.v1':
        raise ValueError('Unsupported original final snapshot')
    if digest({k:v for k,v in raw.items() if k!='snapshot_hash'})!=raw['snapshot_hash']:
        raise ValueError('Original snapshot hash mismatch')
    original=raw['tree']
    if digest({k:v for k,v in original.items() if k!='snapshot_hash'})!=original['snapshot_hash']:
        raise ValueError('Original topology hash mismatch')
    record=original['records']
    record_id=digest(record)
    records.setdefault(record_id,record)
    source={k:v for k,v in original.items() if k not in ['root','records']}
    trees.setdefault(source['snapshot_hash'],dict(source,records_ref=record_id))
    packed={k:v for k,v in raw.items() if k!='tree'}
    packed['format']='qnai.final_snapshot_reference.v1'
    packed['tree_ref']=source['snapshot_hash']
    packed['candidate_id']=digest(dict(kernel='qnai.owned_local_rank.v1',records=record_id,root=original['root'],
        path_widths=original['path_widths'],epsilon=original['config']['epsilon'],guard=raw['guard'],
        specialization=raw['specialization'],narrow=raw['narrow'],models=raw['models']))
    return packed


def pack_snapshot(snapshot,records,trees):
    return pack_raw_snapshot(snapshot.to_dict(),records,trees)


def unpack_snapshot(raw,records,trees):
    if raw.get('format')!='qnai.final_snapshot_reference.v1':
        raise ValueError('Unsupported compact snapshot reference')
    source=trees[raw['tree_ref']]
    key=id(records),id(trees),raw['tree_ref']
    if key not in _TREE_CACHE:
        record_id=source['records_ref']
        if record_id not in _RECORD_CACHE:
            record=Records.from_dict(records[record_id])
            if record.fingerprint!=record_id:
                raise ValueError('Record registry hash mismatch')
            _RECORD_CACHE[record_id]=record
        record=_RECORD_CACHE[record_id]
        config=BuilderConfig.from_dict(source['config'])
        layout=LayoutSpec.from_dict(source['layout']) if 'layout' in source else None
        tree=build_snapshot(record,config=config,layout=layout,learned=source['learned'])
        original=tree.to_dict()
        if original['snapshot_hash']!=source['snapshot_hash'] or tree.height!=source['height'] or list(tree.path_widths)!=source['path_widths']:
            raise ValueError('Frozen topology reconstruction mismatch')
        _TREE_CACHE[key]=(tree,original)
        while len(_TREE_CACHE)>4:
            _TREE_CACHE.popitem(last=False)
    tree,original=_TREE_CACHE[key]
    _TREE_CACHE.move_to_end(key)
    frozen=FinalSnapshot(tree,raw['guard'],raw['specialization'],raw['narrow'],
        tuple((tuple(row['prefix']),FinalPredictor.from_dict(row['model'])) for row in raw['models']))
    models=[dict(prefix=list(prefix),model=model.to_dict()) for prefix,model in frozen.models]
    if models!=raw['models']:
        raise ValueError('Noncanonical frozen model ordering or representation')
    payload=dict(format='qnai.final_snapshot.v1',tree=original,guard=frozen.guard,specialization=frozen.specialization,
                 narrow=frozen.narrow,models=models)
    identity=digest(dict(kernel='qnai.owned_local_rank.v1',records=source['records_ref'],root=original['root'],
        path_widths=original['path_widths'],epsilon=tree.config.epsilon,guard=frozen.guard,
        specialization=frozen.specialization,narrow=frozen.narrow,models=models))
    if digest(payload)!=raw['snapshot_hash'] or identity!=raw['candidate_id']:
        raise ValueError('Frozen model/layout reconstruction mismatch')
    return frozen


def pack_stage(stage,catalogs,tables):
    import copy
    result=copy.deepcopy(stage)
    for catalog in result['plan']['catalogs'].values():
        rows=catalog.pop('rows')
        value=dict(rows=rows,address_bits=catalog['address_bits'],word_bits=catalog['word_bits'])
        previous=catalogs.setdefault(catalog['table_id'],value)
        if previous!=value:
            raise ValueError('Conflicting physical catalog identity')
        catalog['rows_ref']=catalog['table_id']
    for node in result['plan']['frontier']:
        table=node.pop('table')
        identifier=digest(table)
        tables.setdefault(identifier,table)
        node['table_ref']=identifier
    return result


def unpack_stage(stage,catalogs,tables):
    import copy
    result=copy.deepcopy(stage)
    for catalog in result['plan']['catalogs'].values():
        source=catalogs[catalog.pop('rows_ref')]
        if (source['address_bits'],source['word_bits'])!=(catalog['address_bits'],catalog['word_bits']):
            raise ValueError('Physical catalog declared width mismatch')
        catalog['rows']={int(k):v for k,v in source['rows'].items()}
    for node in result['plan']['frontier']:
        node['table']=tables[node.pop('table_ref')]
    return result
