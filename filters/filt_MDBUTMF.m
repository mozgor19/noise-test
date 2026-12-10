function out = filt_MDBUTMF(I)
% MDBUTMF: gürültülü uint8 RGB görsel → temizlenmiş uint8 RGB (kanal başına).
% Filtre kodu run_MDBUTMF_levels.m betiğinden değiştirilmeden alındı (betik legacy/matlab/ altında).
    if size(I, 3) == 1
        I = cat(3, I, I, I);
    end
    out = zeros(size(I), 'uint8');
    for ch = 1:3
        out(:,:,ch) = mdbutmf_filter(I(:,:,ch));
    end
end


function out = mdbutmf_filter(in)
    [r, c] = size(in);
    out = in;
    in  = double(in);
    p   = padarray(in, [1 1], 'symmetric');   % kenar pikselleri de işlensin

    for i = 1:r
        for j = 1:c
            if in(i,j) == 0 || in(i,j) == 255
                window  = p(i:i+2, j:j+2);     % p(i+1,j+1) = in(i,j)
                flat    = reshape(window, 1, 9);
                valid   = flat(flat > 0 & flat < 255);

                if ~isempty(valid)
                    out(i,j) = median(valid);
                else
                    out(i,j) = mean(flat);
                end
            end
        end
    end

    out = uint8(out);
end
