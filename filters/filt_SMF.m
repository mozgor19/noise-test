function out = filt_SMF(I)
% SMF: gürültülü uint8 RGB görsel → temizlenmiş uint8 RGB (kanal başına).
% Filtre kodu run_SMF_levels.m betiğinden değiştirilmeden alındı (betik legacy/matlab/ altında).
    if size(I, 3) == 1
        I = cat(3, I, I, I);
    end
    out = zeros(size(I), 'uint8');
    for ch = 1:3
        out(:,:,ch) = medfilt2(I(:,:,ch), [3 3], 'symmetric');
    end
end
