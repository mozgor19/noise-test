function out = filt_AMF(I)
% AMF: gürültülü uint8 RGB görsel → temizlenmiş uint8 RGB (kanal başına).
% Filtre kodu run_AMF_levels.m betiğinden değiştirilmeden alındı (betik legacy/matlab/ altında).
    if size(I, 3) == 1
        I = cat(3, I, I, I);
    end
    out = zeros(size(I), 'uint8');
    for ch = 1:3
        out(:,:,ch) = adaptive_median(I(:,:,ch), 7);
    end
end


function f = adaptive_median(g, Smax)
    f = g; f(:) = 0;
    alreadyProcessed = false(size(g));

    for k = 3:2:Smax
        zmin = ordfilt2(g, 1, ones(k, k), 'symmetric');
        zmax = ordfilt2(g, k*k, ones(k, k), 'symmetric');
        zmed = medfilt2(g, [k k], 'symmetric');

        processUsingLevelB = (zmed > zmin) & (zmax > zmed) & ~alreadyProcessed;
        zB = (g > zmin) & (zmax > g);

        outputZxy  = processUsingLevelB & zB;
        outputZmed = processUsingLevelB & ~zB;

        f(outputZxy)  = g(outputZxy);
        f(outputZmed) = zmed(outputZmed);

        alreadyProcessed = alreadyProcessed | processUsingLevelB;
        if all(alreadyProcessed(:)), break; end
    end

    f(~alreadyProcessed) = zmed(~alreadyProcessed);
end
