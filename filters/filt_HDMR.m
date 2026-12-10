function out = filt_HDMR(I)
% HDMR: gürültülü uint8 RGB görsel → temizlenmiş uint8 RGB (kanal başına).
% Filtre kodu run_HDMR_levels.m betiğinden değiştirilmeden alındı (betik legacy/matlab/ altında).
    if size(I, 3) == 1
        I = cat(3, I, I, I);
    end
    A = double(I);
    out = zeros(size(I), 'uint8');
    for ch = 1:3
        out(:,:,ch) = uint8(hdmr_filter_channel(A(:,:,ch)));
    end
end


function A = hdmr_filter_channel(A)
    [m, n] = size(A);

    for i = 1:m
        for j = 1:n
            if A(i,j) == 255
                A(i,j) = 0;
            end
        end
    end

    pA = padarray(A, [3 3], 'symmetric');
    [m, n] = size(A);

    for i = 1:m
        for j = 1:n
            if A(i,j) == 0
                if sum(sum(pA(i+2:i+4, j+2:j+4))) ~= 0
                    R1 = pA(i+2:i+4, j+2:j+4);
                    [~, ~, b] = standartiki(R1);
                    [f0, f11, f12, ~] = hdmr(b);
                    A(i,j) = (median(f11) + median(f12)) / 2 + f0;

                elseif sum(sum(pA(i+1:i+5, j+1:j+5))) ~= 0
                    R1 = pA(i+1:i+5, j+1:j+5);
                    [~, ~, b] = standartiki(R1);
                    [f0, f11, f12, ~] = hdmr(b);
                    A(i,j) = (median(f11) + median(f12)) / 2 + f0;

                elseif sum(sum(pA(i:i+6, j:j+6))) ~= 0
                    R1 = pA(i:i+6, j:j+6);
                    [~, ~, b] = standartiki(R1);
                    [f0, f11, f12, ~] = hdmr(b);
                    A(i,j) = (median(f11) + median(f12)) / 2 + f0;
                end
            end
        end
    end

    for kk = 1:3
        pA = padarray(A, [1 1], 'symmetric');
        [m, n] = size(A);

        for i = 1:m
            for j = 1:n
                if A(i,j) == 0
                    if sum(sum(pA(i:i+2, j:j+2))) ~= 0
                        R1 = pA(i:i+2, j:j+2);
                        [~, ~, b] = standartiki(R1);
                        [f0, f11, f12, ~] = hdmr(b);
                        A(i,j) = (median(f11) + median(f12)) / 2 + f0;
                    end
                end
            end
        end
    end
end
