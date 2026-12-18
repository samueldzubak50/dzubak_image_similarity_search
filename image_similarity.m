%% Zadanie 4: Image Similarity Search (CIFAR-10)
% Pre zadany obrazok najde 5 najpodobnejsich obrazkov z databazy.
% Porovnavaju sa dva pristupy:
%   1. CNN embeddingy (ResNet18 predtrenovana na ImageNete, vrstva pool5, 512 hodnot)
%   2. farebny histogram RGB (8 x 8 x 8 = 512 hodnot)
% Podobnost: cosine similarity a euklidovska vzdialenost.
%
% Potrebne: Deep Learning Toolbox + doplnok
%   "Deep Learning Toolbox Model for ResNet-18 Network" (Home > Add-Ons).
% Spustenie: otvor subor v MATLABe a stlac Run. CIFAR-10 sa stiahne sam.

clear; clc; close all;

%% Nastavenia
dataDir    = 'cifar10_data';   % kam sa rozbali dataset
% Ak si CIFAR-10 stiahol rucne, napis sem celu cestu k suboru, napr.
% archiveFile = 'C:\Users\Jan\Downloads\cifar-10-matlab.tar.gz';
% Ak nechces pouzit rucne stiahnuty subor, nechaj prazdny retazec ''.
archiveFile = '';
outDir     = 'vysledky';       % kam sa ulozia grafy a cisla
perClass   = 100;              % dotazov z kazdej triedy (spolu 1000)
batchSize  = 128;
inputSize  = 224;              % vstup ResNet18
dbLimit    = 10000;            % kolko obrazkov z databazy pouzit (znizit pre rychly test)
rng(42);

classes = {'airplane','automobile','bird','cat','deer', ...
           'dog','frog','horse','ship','truck'};
if ~exist(outDir,'dir'), mkdir(outDir); end

%% 1. Nacitanie dat
% Databaza = testovacia cast CIFAR-10, dotazy = obrazky z trenovacej casti.
% Dotaz teda nie je v databaze a nenajde sam seba.
[Xtrain, ytrain, Xtest, ytest] = nacitajCifar10(dataDir, archiveFile);

nDb = min(dbLimit, size(Xtest,4));
dbIdx = randperm(size(Xtest,4), nDb);
Xdb   = Xtest(:,:,:,dbIdx);
dbLab = ytest(dbIdx);

qIdx = [];
for c = 1:10
    p = find(ytrain == c);
    p = p(randperm(numel(p), perClass));
    qIdx = [qIdx; p(:)]; %#ok<AGROW>
end
Xq   = Xtrain(:,:,:,qIdx);
qLab = ytrain(qIdx);
fprintf('Databaza: %d obrazkov, dotazy: %d\n', nDb, numel(qLab));

%% 2. Priznaky
net = resnet18;   % predtrenovana siet, vaha sa nemenia

tic;
fprintf('CNN embeddingy databazy...\n');
dbCnn = cnnEmbeddings(net, Xdb, batchSize, inputSize);
fprintf('CNN embeddingy dotazov...\n');
qCnn  = cnnEmbeddings(net, Xq,  batchSize, inputSize);
tCnn = toc;

tic;
dbCol = farebnyHistogram(Xdb);
qCol  = farebnyHistogram(Xq);
tCol = toc;
fprintf('Cas extrakcie: CNN %.0f s, farba %.1f s\n', tCnn, tCol);

%% 3. Vyhladavanie a vyhodnotenie
nazvy = {'CNN + cosine','CNN + euklid','Farba + cosine','Farba + euklid'};
idxAll = cell(1,4);
idxAll{1} = hladaj(qCnn, dbCnn, 'cosine', 10);
idxAll{2} = hladaj(qCnn, dbCnn, 'euklid', 10);
idxAll{3} = hladaj(qCol, dbCol, 'cosine', 10);
idxAll{4} = hladaj(qCol, dbCol, 'euklid', 10);

P1 = zeros(4,1); P5 = zeros(4,1); P10 = zeros(4,1);
P5query = zeros(numel(qLab),4);
for m = 1:4
    hits = dbLab(idxAll{m}) == qLab;       % 1000 x 10 logicka matica
    P1(m)  = mean(hits(:,1));
    P5(m)  = mean(mean(hits(:,1:5),2));
    P10(m) = mean(mean(hits(:,1:10),2));
    P5query(:,m) = mean(hits(:,1:5),2);
end
T = table(nazvy', P1, P5, P10, 'VariableNames', {'Metoda','P1','P5','P10'});
disp(T);
writetable(T, fullfile(outDir,'metriky.csv'));

% Precision@5 podla tried
P5class = zeros(10,4);
for c = 1:10
    P5class(c,:) = mean(P5query(qLab==c,:),1);
end
Tc = array2table(P5class, 'VariableNames', {'CNN_cos','CNN_euk','Farba_cos','Farba_euk'});
Tc.Trieda = classes';
Tc = movevars(Tc, 'Trieda', 'Before', 1);
disp(Tc);
writetable(Tc, fullfile(outDir,'p5_podla_tried.csv'));

%% 4. Galerie (po jeden dotaz z kazdej triedy, rovnake dotazy pre obe metody)
show = zeros(1,10);
for c = 1:10
    p = find(qLab == c);
    show(c) = p(randi(numel(p)));
end
galeria(fullfile(outDir,'galeria_cnn.png'),   Xq, qLab, Xdb, dbLab, idxAll{1}, show, 'CNN + cosine',   classes);
galeria(fullfile(outDir,'galeria_farba.png'), Xq, qLab, Xdb, dbLab, idxAll{3}, show, 'Farba + cosine', classes);

%% 5. Grafy
% Precision@5 podla tried
f = figure('Visible','off','Position',[100 100 900 400]);
bar(categorical(classes, classes), [P5class(:,1) P5class(:,3)]);
hold on; yline(0.1, '--', 'nahodny vyber (0.10)');
legend({'CNN embeddingy','farebne histogramy'}, 'Location','best');
ylabel('Precision@5'); ylim([0 1]); grid on;
exportgraphics(f, fullfile(outDir,'p5_podla_tried.png'), 'Resolution', 130); close(f);

% Matice zamien: riadok = trieda dotazu, stlpec = trieda najdeneho obrazka
maticaZamien(fullfile(outDir,'matica_cnn.png'),   idxAll{1}, qLab, dbLab, 'CNN + cosine',   classes);
maticaZamien(fullfile(outDir,'matica_farba.png'), idxAll{3}, qLab, dbLab, 'Farba + cosine', classes);

save(fullfile(outDir,'vysledky.mat'), 'T', 'Tc', 'tCnn', 'tCol');
fprintf('Hotovo, vystupy su v priecinku %s\n', outDir);


%% ======================= pomocne funkcie =======================

function [Xtrain, ytrain, Xtest, ytest] = nacitajCifar10(dataDir, archiveFile)
    folder = fullfile(dataDir, 'cifar-10-batches-mat');
    if ~exist(folder, 'dir')
        if ~exist(dataDir, 'dir'), mkdir(dataDir); end
        if ~isempty(archiveFile)
            archive = archiveFile;
            if ~exist(archive, 'file')
                error('Subor %s neexistuje. Skontroluj cestu v archiveFile.', archive);
            end
        else
            archive = fullfile(dataDir, 'cifar-10-matlab.tar.gz');
        end
        if ~exist(archive, 'file')
            fprintf('Stahujem CIFAR-10 (cca 175 MB), moze to trvat niekolko minut...\n');
            opts = weboptions('Timeout', 1200);
            websave(archive, 'https://www.cs.toronto.edu/~kriz/cifar-10-matlab.tar.gz', opts);
        else
            fprintf('Pouzivam uz stiahnuty subor %s\n', archive);
        end
        fprintf('Rozbalujem...\n');
        untar(archive, dataDir);
    end
    Xtrain = []; ytrain = [];
    for b = 1:5
        s = load(fullfile(folder, sprintf('data_batch_%d.mat', b)));
        Xtrain = cat(4, Xtrain, riadkyNaObrazky(s.data));
        ytrain = [ytrain; double(s.labels(:)) + 1]; %#ok<AGROW>
    end
    s = load(fullfile(folder, 'test_batch.mat'));
    Xtest = riadkyNaObrazky(s.data);
    ytest = double(s.labels(:)) + 1;      % triedy 1..10
end

function X = riadkyNaObrazky(data)
    % data je N x 3072: najprv 1024 hodnot R, potom G, potom B, po riadkoch obrazka
    N = size(data,1);
    X = reshape(data', 32, 32, 3, N);     % poradie (stlpec, riadok, kanal, obrazok)
    X = permute(X, [2 1 3 4]);            % (riadok, stlpec, kanal, obrazok)
end

function F = cnnEmbeddings(net, X, batchSize, inputSize)
    N = size(X,4);
    F = zeros(N, 512, 'single');
    for i = 1:batchSize:N
        j = min(i+batchSize-1, N);
        B = imresize(single(X(:,:,:,i:j)), [inputSize inputSize]);   % hodnoty 0..255
        F(i:j,:) = activations(net, B, 'pool5', 'OutputAs', 'rows', ...
                               'MiniBatchSize', batchSize);
        if mod((i-1)/batchSize, 20) == 0
            fprintf('  %d / %d\n', i-1, N);
        end
    end
end

function H = farebnyHistogram(X)
    % Kazdy kanal RGB sa rozdeli na 8 urovni -> 512 farebnych kosikov.
    N = size(X,4);
    Q = floor(double(X) / 32);                                  % 0..7
    code = Q(:,:,1,:)*64 + Q(:,:,2,:)*8 + Q(:,:,3,:) + 1;       % 1..512
    code = reshape(code, 1024, N);
    H = zeros(N, 512);
    for i = 1:N
        H(i,:) = accumarray(code(:,i), 1, [512 1])' / 1024;
    end
end

function idx = hladaj(Q, DB, metrika, k)
    Q = double(Q); DB = double(DB);
    if strcmp(metrika, 'cosine')
        Qn  = Q  ./ max(vecnorm(Q,2,2),  eps);
        DBn = DB ./ max(vecnorm(DB,2,2), eps);
        S = Qn * DBn';                                   % cosine podobnost
        [~, idx] = maxk(S, k, 2);
    else
        D = sum(Q.^2,2) + sum(DB.^2,2)' - 2*(Q*DB');     % stvorec euklidovskej vzdialenosti
        [~, idx] = mink(D, k, 2);
    end
end

function galeria(file, Xq, qLab, Xdb, dbLab, idx, show, naslov, classes)
    f = figure('Visible','off','Position',[100 100 900 1500]);
    tl = tiledlayout(numel(show), 6, 'TileSpacing','compact', 'Padding','compact');
    title(tl, naslov);
    for r = 1:numel(show)
        qi = show(r);
        nexttile; zobraz(Xq(:,:,:,qi), [0 0 0]);
        title(['dotaz: ' classes{qLab(qi)}], 'FontSize', 8);
        for c = 1:5
            j = idx(qi,c);
            ok = dbLab(j) == qLab(qi);
            if ok, col = [0 0.6 0]; else, col = [0.85 0 0]; end
            nexttile; zobraz(Xdb(:,:,:,j), col);
            title(classes{dbLab(j)}, 'FontSize', 8, 'Color', col);
        end
    end
    exportgraphics(f, file, 'Resolution', 130);
    close(f);
end

function zobraz(img, col)
    image(img); axis image;
    set(gca, 'XTick',[], 'YTick',[], 'Box','on', ...
        'XColor',col, 'YColor',col, 'LineWidth',3);
end

function maticaZamien(file, idx, qLab, dbLab, naslov, classes)
    M = zeros(10,10);
    for c = 1:10
        najdene = dbLab(idx(qLab==c, 1:5));
        M(c,:) = histcounts(najdene(:), 0.5:1:10.5) / numel(najdene);
    end
    f = figure('Visible','off','Position',[100 100 600 520]);
    imagesc(M, [0 1]); colormap(flipud(gray)); colorbar;
    xticks(1:10); xticklabels(classes); xtickangle(60);
    yticks(1:10); yticklabels(classes);
    xlabel('trieda najdeneho obrazka'); ylabel('trieda dotazu');
    title(naslov); axis image;
    exportgraphics(f, file, 'Resolution', 130);
    close(f);
end
