% Hattın 2. adımı: gürültü ekleme + 6 klasik filtre. prepare_data.py'den sonra, proje kökünde çalıştırın.
%
%   data/<ds>/clean/<img>.png  →  data/<ds>/noisy_<lv>/<img>.png      (imnoise, kanal başına S&P)
%                              →  data/<ds>/<YÖNTEM>_<lv>/<img>.png   (filters/filt_<YÖNTEM>.m)
%
% Kaldığı yerden devam eder: var olan çıktılar atlanır; dosyalar önce .part olarak yazılıp sonra
% yeniden adlandırılır, böylece yarıda kesilen bir yazım tamamlanmış sayılmaz.
% Gürültü yalnızca (görsel adı, seviye) çiftine bağlı bir seed ile üretilir: sıra, yeniden başlatma
% ya da görsel eklenmesi (ImageNet pilot 1 → 5 görsel/sınıf) mevcut gürültülü görselleri değiştirmez.
% Süreler data/<ds>/timing.csv dosyasına eklenir (yöntem, seviye, görsel sayısı, saniye, işçi sayısı).

clc; clear;
addpath('filters');

DATASETS = {'cbsd68', 'div2k_valid', 'caltech256', 'imagenet'};   % küçükten büyüğe: hata erken görünsün
LEVELS   = [10 30 50 70 90];
METHODS  = {'SMF', 'AMF', 'MDBUTMF', 'DAMF', 'EMPR', 'HDMR'};

pool = gcp;   % Parallel Computing Toolbox havuzu
for d = 1:numel(DATASETS)
    ds = fullfile('data', DATASETS{d});
    files = dir(fullfile(ds, 'clean', '*.png'));
    if isempty(files)
        fprintf('%s: clean/ bos ya da yok, atlandi.\n', ds);
        continue;
    end
    names = {files.name};
    fprintf('\n=== %s: %d gorsel ===\n', ds, numel(names));

    for lv = LEVELS
        noisy_dir = fullfile(ds, sprintf('noisy_%d', lv));
        todo = pending(noisy_dir, names);
        for i = 1:numel(todo)
            I = imread(fullfile(ds, 'clean', todo{i}));
            rng(noise_seed(todo{i}, lv), 'twister');
            save_png(imnoise(I, 'salt & pepper', lv / 100), fullfile(noisy_dir, todo{i}));
        end
        fprintf('%%%d gurultu: %d yeni\n', lv, numel(todo));

        for m = 1:numel(METHODS)
            out_dir = fullfile(ds, sprintf('%s_%d', METHODS{m}, lv));
            todo = pending(out_dir, names);
            if isempty(todo), continue; end
            filt = str2func(['filt_' METHODS{m}]);
            t0 = tic;
            parfor i = 1:numel(todo)
                I = imread(fullfile(noisy_dir, todo{i}));
                save_png(filt(I), fullfile(out_dir, todo{i}));
            end
            sec = toc(t0);
            fprintf('  %-8s %%%d: %d gorsel, %.1f s\n', METHODS{m}, lv, numel(todo), sec);
            log_time(fullfile(ds, 'timing.csv'), METHODS{m}, lv, numel(todo), sec, pool.NumWorkers);
        end
    end
end
disp('Hat tamamlandi.');


function todo = pending(out_dir, names)
    if ~exist(out_dir, 'dir'), mkdir(out_dir); end
    todo = names(~cellfun(@(n) isfile(fullfile(out_dir, n)), names));
end

function s = noise_seed(name, lv)
    s = mod(double(java.lang.String(sprintf('%s|%d', name, lv)).hashCode()), 2^32);
end

function save_png(I, path)
    tmp = [path '.part'];
    imwrite(I, tmp, 'png');
    movefile(tmp, path);
end

function log_time(path, method, lv, n, sec, workers)
    new = ~isfile(path);
    f = fopen(path, 'a');
    if new, fprintf(f, 'method,level,n,seconds,workers\n'); end
    fprintf(f, '%s,%d,%d,%.3f,%d\n', method, lv, n, sec, workers);
    fclose(f);
end
