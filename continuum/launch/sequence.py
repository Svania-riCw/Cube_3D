import json,os
from pathlib import Path
from cube_model import validate_and_solve,apply_moves,SOLVED_STATE
src=Path('.cube-local/vlm-exhibit/dec30/physical')
trace=json.loads((src/'trace.json').read_text())
stop=trace['events'][-1]
solution=validate_and_solve(stop['board'])['moves']
assert len(solution)==trace['moves'] and apply_moves(stop['board'],solution)==SOLVED_STATE
trace['solution']=solution
Path(os.environ['MIRROR_WORK'],'sequence.json').write_text(json.dumps(trace))
