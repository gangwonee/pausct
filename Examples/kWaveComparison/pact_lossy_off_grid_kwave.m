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
kgrid.setTime(double(a.Nt) + 1, a.dt);
medium.sound_speed = a.vp;
medium.density = a.den;
medium.sound_speed_ref = 'max';
medium.alpha_coeff = a.aa;
medium.alpha_power = a.y;

receiver = kWaveArray('BLITolerance', a.tolerance, 'BLIType', 'sinc', 'SinglePrecision', true);
for j = 1:size(a.centers, 1)
    receiver.addCustomElement(a.centers(j, :).', a.dx, 1, '');
end
sensor.mask = receiver.getArrayBinaryMask(kgrid);
source.p0 = a.p0;

data = kspaceFirstOrder2DG(kgrid, medium, source, sensor, ...
    'BinaryPath', [binary_path, filesep], 'DeviceNum', 0, 'NumThreads', 8, ...
    'PMLInside', true, 'PMLSize', double([a.pml, a.pml]), ...
    'PMLAlpha', [a.pml_alpha, a.pml_alpha], 'Smooth', false, 'PlotSim', false, ...
    'DataPath', out, 'DataName', 'pact_lossy_off_grid', 'DeleteData', true);
pressure = single(receiver.combineSensorData(kgrid, data).');
save(fullfile(out, 'pact_lossy_off_grid_kwave.mat'), 'pressure', '-v7');
