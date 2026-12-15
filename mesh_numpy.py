#!/usr/bin/env python3
"""Simulate a homogeneous elastic surface using a mass-spring model.

All physical quantities use SI units. Run with --headless --no-plot
for a numerical simulation without graphical dependencies.
"""
import argparse

import numpy as np

# Physical parameters
N = 32
mesh_size = 0.05               # m, edge to edge
m = 0.00016                   # kg per movable node
r = 0.00032                   # m, drawing radius
k = 200.0                     # N/m, neighbour springs
k2 = k / 1000                 # N/m, anchor springs
f = (0.0, 0.0, -0.01)        # N per fully loaded node
posx, posy = 0.0, 0.0         # m
DT = 0.0001                   # s
DAMPING = 0.1                 # coefficient of cubic velocity drag
LINEAR_DAMPING = 0.03         # kg/s, improves settling near equilibrium
FORCE_TOL = 1e-6              # N, net force per node
VELOCITY_TOL = 1e-4           # m/s
MIN_STEPS = 100
MAX_STEPS = 200_000
WINW = WINH = 600
SCALE = 8000                  # pixels per meter


def create_surface(posx, posy, f, N=N, mesh_size=mesh_size,
                   k=k, k2=k2, diagonal=True):
    """Build flat grid, coincident fixed anchors and homogeneous springs."""
    if N < 2 or mesh_size <= 0 or k <= 0 or k2 <= 0:
        raise ValueError("Grid size and spring stiffnesses must be positive; N >= 2")
    axis = np.linspace(-mesh_size / 2, mesh_size / 2, N)
    x, y = np.meshgrid(axis, axis)
    start = np.column_stack((x.ravel(), y.ravel(), np.zeros(N*N)))
    n = len(start)
    radius = mesh_size / 10
    distance2 = (start[:, 0] - posx)**2 + (start[:, 1] - posy)**2
    loaded = distance2 <= radius**2
    inner = distance2 <= radius**2 / 2
    if not loaded.any():
        raise ValueError('No nodes inside force application area')
    external = np.zeros_like(start)
    external[loaded] = np.asarray(f, dtype=float) / 2
    external[inner] = f
    a, b, stiffness = [], [], []

    def connect(i, j, ks):
        a.append(i)
        b.append(j)
        stiffness.append(ks)

    for iy in range(N):
        for ix in range(N):
            i = iy*N + ix
            connect(i, n+i, k2)
            if ix > 0:
                connect(i, i-1, k)
            if iy > 0:
                connect(i, i-N, k)
            if diagonal and iy > 0 and ix > 0:
                connect(i, i-N-1, k)
    a, b = np.asarray(a), np.asarray(b)
    positions = np.vstack((start, start.copy()))
    rest = np.linalg.norm(positions[b]-positions[a], axis=1)
    print('Number of masses:', n)
    print('Number of springs:', len(a))
    print('Force application radius:', radius)
    print('Loaded masses:', loaded.sum())
    print('Total applied force:', external.sum(axis=0))
    return start, positions, external, loaded, a, b, np.asarray(stiffness), rest


def simulate(surface, displaying=True, mass=m, dt=DT):
    """Integrate movable nodes until convergence, interruption or the step limit.

    Return initial and final movable-node positions in meters, shaped (N*N, 3).
    """
    if mass <= 0 or dt <= 0:
        raise ValueError("Mass and time step must be positive")
    start, positions, external, loaded, a, b, stiffness, rest = surface
    positions = positions.copy()
    n = len(start)
    velocities = np.zeros_like(start)
    # Fixed anchors are never integrated.
    if displaying:
        import pygame
        pygame.init()
        screen = pygame.display.set_mode((2*WINW+1, WINH))
        pygame.display.set_caption('Homogeneous mass-spring surface: XY | ZY')
        clock = pygame.time.Clock()

    def draw():
        screen.fill((0, 0, 0))
        p = positions
        xy = np.column_stack((WINW/2 + SCALE*p[:,0], WINH/2-SCALE*p[:,1])).astype(int)
        zy = np.column_stack((WINW+1+WINW/2+SCALE*p[:,2], WINH/2-SCALE*p[:,1])).astype(int)
        for i, j in zip(a, b):
            if j >= n:  # hide anchor springs
                continue
            pygame.draw.aaline(screen, (80,110,150), xy[i], xy[j])
            pygame.draw.aaline(screen, (80,110,150), zy[i], zy[j])
        for i in range(n):
            color = (246,64,44) if loaded[i] else (255,255,255)
            pygame.draw.circle(screen, color, xy[i], max(1,int(r*SCALE)))
            pygame.draw.circle(screen, color, zy[i], max(1,int(r*SCALE)))
        pygame.draw.line(screen, (255,0,0), (WINW,0), (WINW,WINH))
        pygame.display.flip()

    status = 'step limit reached'
    for step in range(1, MAX_STEPS+1):
        if displaying and step % 50 == 1:
            if any(e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE) for e in pygame.event.get()):
                status = 'stopped by user'
                break
        vectors = positions[b] - positions[a]
        lengths = np.linalg.norm(vectors, axis=1)
        directions = np.divide(vectors, lengths[:,None], out=np.zeros_like(vectors), where=lengths[:,None]>0)
        spring_forces = (stiffness*(lengths-rest))[:,None]*directions
        forces = np.zeros_like(positions)
        forces[:n] = external
        # bincount is equivalent to add.at here, but faster for this grid.
        for c in range(3):
            forces[:,c] += np.bincount(a, weights=spring_forces[:,c], minlength=2*n)
            forces[:,c] -= np.bincount(b, weights=spring_forces[:,c], minlength=2*n)
        forces = forces[:n]
        forces -= DAMPING*velocities*np.sum(velocities**2, axis=1)[:,None]
        forces -= LINEAR_DAMPING * velocities
        velocities += dt*forces/mass
        positions[:n] += dt*velocities
        if not np.isfinite(positions).all() or np.abs(positions).max()>1:
            raise RuntimeError('Unstable simulation: reduce DT or applied force')
        max_force = np.linalg.norm(forces,axis=1).max()
        max_velocity = np.linalg.norm(velocities,axis=1).max()
        if step % 5000 == 0:
            print(f'Step {step}: max force={max_force:.3g} N, max velocity={max_velocity:.3g} m/s, min z={positions[:n,2].min():.5g} m')
        if displaying and step % 100 == 0:
            draw()
            clock.tick(60)
        if step >= MIN_STEPS and max_force < FORCE_TOL and max_velocity < VELOCITY_TOL:
            status = 'converged'
            break
    if displaying:
        pygame.quit()
    print(f'Simulation {status} after {step} steps')
    return start.copy(), positions[:n].copy()


def deformation_field(points, transform, mesh_size=mesh_size):
    """Return normalized coordinates/displacement, each shaped (3, N*N)."""
    points = points * (2/mesh_size)
    transform = transform * (2/mesh_size)
    return points.T, transform.T, (transform-points).T


def plot_output(start, final, mesh_size=mesh_size):
    """Plot the initial and final node positions in millimeters."""
    import matplotlib.pyplot as plt
    displacement = final-start
    fig = plt.figure(figsize=(12, 5))
    for i, (data,title) in enumerate([(start,'Initial surface'),(final,'Deformed surface')],1):
        ax = fig.add_subplot(1,2,i,projection='3d')
        ax.scatter(*(data.T*1000), c=displacement[:,2]*1000, cmap='viridis', s=8)
        ax.set(xlabel='x (mm)',ylabel='y (mm)',zlabel='z (mm)',title=title)
        ax.set_xlim(-mesh_size*500,mesh_size*500)
        ax.set_ylim(-mesh_size*500,mesh_size*500)
        ax.set_zlim(min(-1,final[:,2].min()*1100),max(1,final[:,2].max()*1100))
    fig.tight_layout()
    plt.show()


def main():
    """Run the default simulation from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--headless', action='store_true', help='Disable Pygame animation')
    parser.add_argument('--no-plot', action='store_true', help='Disable final Matplotlib plot')
    args = parser.parse_args()
    surface = create_surface(posx, posy, f)
    start_position, final_position = simulate(surface, displaying=not args.headless)
    displacement = final_position-start_position
    print('Maximum downward deformation:', -displacement[:,2].min(), 'm')
    if not args.no_plot:
        plot_output(start_position, final_position)


if __name__ == '__main__':
    main()
