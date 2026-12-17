"""Explicit CPU selection for portable case launchers; no solver changes."""
def select_cpu_affinity(allowed,threads,explicit=None,windows=False):
    allowed=list(allowed)
    if threads<1 or threads>len(allowed):raise ValueError('CPU count exceeds available affinity')
    if explicit:
        selected=[int(x.strip()) for x in explicit.split(',')]
        if len(selected)!=threads or len(set(selected))!=threads:raise ValueError('GYROID_CPU_IDS must list exactly GYROID_THREADS distinct CPUs')
    else:
        preferred=list(range(16,16+threads))
        selected=preferred if windows and set(preferred)<=set(allowed) else allowed[:threads]
    if not set(selected)<=set(allowed):raise ValueError('Selected CPUs are outside the process allocation')
    return selected
