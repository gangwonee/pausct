clear;
maxNumCompThreads(8);
path = fileparts(mfilename('fullpath'));
a = load(fullfile(path, 'inputs', 'input.mat'));
out = fullfile(path, 'results');
if ~isfolder(out), mkdir(out); end
binary_path = getenv('KWAVE_BINARY_PATH');
if isempty(binary_path), binary_path = fullfile(fileparts(which('kWaveGrid')), 'binaries'); end
N = double(a.N);
kgrid = kWaveGrid(N(1), a.dx, N(2), a.dx);
kgrid.setTime(double(a.Nt), a.dt);
medium.sound_speed = a.vp;
medium.density = a.den;
medium.sound_speed_ref = 'max';
medium.alpha_coeff = a.aa;
medium.alpha_power = a.y;
medium.BonA = a.BonA;

indices = double(a.indices) + 1;
nodes = sub2ind(N, indices(:, 1), indices(:, 2));
sensor.mask = false(N);
sensor.mask(nodes) = true;
[~, order] = sort(nodes);
[~, restore] = sort(order);
tx = double(a.tx(:)) + 1;
signal = repmat(a.velocity(:).', numel(tx), 1);
mask = false(N);
mask(nodes(tx)) = true;
[~, source_order] = sort(nodes(tx));
sx = signal .* a.normals(tx, 1);
sy = signal .* a.normals(tx, 2);
source.u_mask = mask;
source.ux = sx(source_order, :);
source.uy = sy(source_order, :);
source.u_mode = 'additive';

data = kspaceFirstOrder2DG(kgrid, medium, source, sensor, ...
    'BinaryPath', [binary_path, filesep], 'DeviceNum', 0, 'NumThreads', 8, ...
    'PMLInside', true, 'PMLSize', double([a.pml, a.pml]), ...
    'PMLAlpha', [a.pml_alpha, a.pml_alpha], 'Smooth', false, 'PlotSim', false, ...
    'DataPath', out, 'DataName', 'usct_nonlinear_velocity_on_grid', 'DeleteData', true);
pressure = single(data(restore, :).');
pressure = [zeros(1, size(pressure, 2), 'single'); pressure];
save(fullfile(out, 'usct_nonlinear_velocity_on_grid_kwave.mat'), 'pressure', '-v7');
