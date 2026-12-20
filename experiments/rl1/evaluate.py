"""Run matched controls, a locally trained policy, or the published RL-1 checkpoint."""
import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor

from cavern import NEW, OLD, ORIG, REPO, ROOT, check, simulate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('group', choices=['controls', 'C', 'published'])
    parser.add_argument('--historical', action='store_true', help='Only the original ten seeds')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('Use at least one worker')
    check()
    model = ORIG
    if args.group == 'published':
        model = REPO / 'models/rl1/gru.pt'
        expected = (model.parent / 'SHA256SUMS').read_text().split()[0]
        if hashlib.sha256(model.read_bytes()).hexdigest() != expected:
            raise ValueError('Published checkpoint checksum mismatch')
    elif args.group == 'C':
        model = ROOT / 'train/b10/gru.pt'
    seeds = OLD if args.historical else OLD + NEW
    groups = ['A', 'B'] if args.group == 'controls' else ['C']
    jobs = []
    digest = hashlib.sha256(model.read_bytes()).hexdigest()
    for group in groups:
        folder = ROOT / group
        folder.mkdir(parents=True, exist_ok=True)
        marker = ROOT / f'{group}.sha256'
        if marker.exists():
            if marker.read_text().strip() != digest:
                parser.error(f'Different model in {folder}. Choose a fresh RL1_OUT.')
        elif any(folder.iterdir()):
            parser.error(f'Unverified results in {folder}. Choose a fresh RL1_OUT.')
        else:
            marker.write_text(digest + '\n')
        for seed in seeds:
            if not (folder / str(seed) / 'summary.json').exists():
                jobs.append((folder, model, seed, 1000, group == 'B', False))
    print('Output:', ROOT, 'New trials:', len(jobs), flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for job, result in zip(jobs, pool.map(simulate, jobs)):
            seed, living, eggs, decisions = result
            print(job[0].name, seed, 'living', living, 'egg sacs', eggs,
                  'decisions', decisions, flush=True)
    for group in groups:
        import json
        rows = [json.loads((ROOT / group / str(seed) / 'summary.json').read_text())
                for seed in seeds]
        print(group, 'established', sum(r['living'] > 2 for r in rows), '/', len(rows),
              'living', sum(r['living'] for r in rows))


if __name__ == '__main__':
    main()
