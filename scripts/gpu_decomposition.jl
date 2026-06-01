using CUDA

cuda_backend_functional() = CUDA.functional()

@inline gpu_norm3(ax, ay, az) = sqrt(ax * ax + ay * ay + az * az)

@inline function gpu_normalize3(ax, ay, az, tol)
    mag = gpu_norm3(ax, ay, az)
    mag <= tol && return (zero(ax), zero(ax), zero(ax))
    invmag = inv(mag)
    return (ax * invmag, ay * invmag, az * invmag)
end

@inline function gpu_choose_perp_axes(b1, b2, b3, tol)
    z = zero(b1)
    o = one(b1)
    ref1, ref2, ref3 = abs(b1) < oftype(b1, 0.9) ? (o, z, z) : (z, o, z)
    e1x, e1y, e1z = gpu_normalize3(cross3(b1, b2, b3, ref1, ref2, ref3)..., tol)
    e2x, e2y, e2z = gpu_normalize3(cross3(e1x, e1y, e1z, b1, b2, b3)..., tol)
    return (e1x, e1y, e1z), (e2x, e2y, e2z)
end

function decompose_snapshot_mode_fields_kernel!(
    uA1h, uA2h, uA3h, uS1h, uS2h, uS3h, uF1h, uF2h, uF3h,
    bA1h, bA2h, bA3h, bS1h, bS2h, bS3h, bF1h, bF2h, bF3h,
    rhoSh, rhoFh,
    uxh, uyh, uzh, bxh, byh, bzh,
    dk, ny, nz, b1, b2, b3, B0mag, rho_mean, VA, α, a, tol,
)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    j = (blockIdx().y - 1) * blockDim().y + threadIdx().y
    k = (blockIdx().z - 1) * blockDim().z + threadIdx().z

    nkr, nyh, nzh = size(uxh)
    if i <= nkr && j <= nyh && k <= nzh
        kx = (i - 1) * dk
        jy = j - 1
        jy > ny ÷ 2 && (jy -= ny)
        ky = jy * dk
        kz_idx = k - 1
        kz_idx > nz ÷ 2 && (kz_idx -= nz)
        kz = kz_idx * dk

        k2 = kx * kx + ky * ky + kz * kz
        if k2 > tol
            z = zero(dk)
            o = one(dk)
            two = o + o
            four = two + two
            half = o / two
            kabs = sqrt(k2)
            kpar = dot3(kx, ky, kz, b1, b2, b3)
            kpar_abs = abs(kpar)
            kpx = kx - kpar * b1
            kpy = ky - kpar * b2
            kpz = kz - kpar * b3
            kperp = gpu_norm3(kpx, kpy, kpz)

            ξA1 = z; ξA2 = z; ξA3 = z
            ξS1 = z; ξS2 = z; ξS3 = z
            ξF1 = z; ξF2 = z; ξF3 = z
            cS = z
            cF = z

            if kperp <= tol
                eS, eA = gpu_choose_perp_axes(b1, b2, b3, tol)
                ξF1, ξF2, ξF3 = b1, b2, b3
                ξS1, ξS2, ξS3 = eS
                ξA1, ξA2, ξA3 = eA
                cS = ifelse(a < VA, a, VA)
                cF = ifelse(a > VA, a, VA)
            else
                eperp1, eperp2, eperp3 = gpu_normalize3(kpx, kpy, kpz, tol)
                ξA1, ξA2, ξA3 = gpu_normalize3(cross3(eperp1, eperp2, eperp3, b1, b2, b3)..., tol)
                cosθ = kpar_abs / kabs
                disc = (o + α) * (o + α) - four * α * cosθ * cosθ
                D = sqrt(disc > z ? disc : z)
                s_par = (-o + α - D) * kpar_abs
                s_perp = (o + α - D) * kperp
                f_par = (-o + α + D) * kpar_abs
                f_perp = (o + α + D) * kperp
                ξS1, ξS2, ξS3 = gpu_normalize3(
                    s_par * b1 + s_perp * eperp1,
                    s_par * b2 + s_perp * eperp2,
                    s_par * b3 + s_perp * eperp3,
                    tol,
                )
                ξF1, ξF2, ξF3 = gpu_normalize3(
                    f_par * b1 + f_perp * eperp1,
                    f_par * b2 + f_perp * eperp2,
                    f_par * b3 + f_perp * eperp3,
                    tol,
                )
                cF = sqrt(max(half * VA * VA * ((o + α) + D), z))
                cS = sqrt(max(half * VA * VA * ((o + α) - D), z))
            end

            kh1, kh2, kh3 = kx / kabs, ky / kabs, kz / kabs
            uxv = @inbounds uxh[i, j, k]
            uyv = @inbounds uyh[i, j, k]
            uzv = @inbounds uzh[i, j, k]
            aA = project_complex(uxv, uyv, uzv, ξA1, ξA2, ξA3)
            aS = project_complex(uxv, uyv, uzv, ξS1, ξS2, ξS3)
            aF = project_complex(uxv, uyv, uzv, ξF1, ξF2, ξF3)

            @inbounds uA1h[i, j, k] = aA * ξA1
            @inbounds uA2h[i, j, k] = aA * ξA2
            @inbounds uA3h[i, j, k] = aA * ξA3
            @inbounds uS1h[i, j, k] = aS * ξS1
            @inbounds uS2h[i, j, k] = aS * ξS2
            @inbounds uS3h[i, j, k] = aS * ξS3
            @inbounds uF1h[i, j, k] = aF * ξF1
            @inbounds uF2h[i, j, k] = aF * ξF2
            @inbounds uF3h[i, j, k] = aF * ξF3

            bxv = @inbounds bxh[i, j, k]
            byv = @inbounds byh[i, j, k]
            bzv = @inbounds bzh[i, j, k]
            aBA = project_complex(bxv, byv, bzv, ξA1, ξA2, ξA3)
            @inbounds bA1h[i, j, k] = aBA * ξA1
            @inbounds bA2h[i, j, k] = aBA * ξA2
            @inbounds bA3h[i, j, k] = aBA * ξA3

            tmpS1, tmpS2, tmpS3 = cross3(b1, b2, b3, ξS1, ξS2, ξS3)
            tmpF1, tmpF2, tmpF3 = cross3(b1, b2, b3, ξF1, ξF2, ξF3)
            bdirS1, bdirS2, bdirS3 = cross3(kh1, kh2, kh3, tmpS1, tmpS2, tmpS3)
            bdirF1, bdirF2, bdirF3 = cross3(kh1, kh2, kh3, tmpF1, tmpF2, tmpF3)
            sscale = cS > tol ? B0mag / cS : z
            fscale = cF > tol ? B0mag / cF : z
            @inbounds bS1h[i, j, k] = sscale * aS * bdirS1
            @inbounds bS2h[i, j, k] = sscale * aS * bdirS2
            @inbounds bS3h[i, j, k] = sscale * aS * bdirS3
            @inbounds bF1h[i, j, k] = fscale * aF * bdirF1
            @inbounds bF2h[i, j, k] = fscale * aF * bdirF2
            @inbounds bF3h[i, j, k] = fscale * aF * bdirF3
            @inbounds rhoSh[i, j, k] = cS > tol ? (rho_mean / cS) * aS * dot3(kh1, kh2, kh3, ξS1, ξS2, ξS3) : zero(uxv)
            @inbounds rhoFh[i, j, k] = cF > tol ? (rho_mean / cF) * aF * dot3(kh1, kh2, kh3, ξF1, ξF2, ξF3) : zero(uxv)
        end
    end
    return nothing
end

function decompose_snapshot_mode_fields_gpu(snapshot, meta::CaseMetadata; T::DataType = Float64)
    CUDA.functional() || error("CUDA is not functional on this machine")
    ρ = Float64.(snapshot.ρ)
    ux = Float64.(snapshot.ux)
    uy = Float64.(snapshot.uy)
    uz = Float64.(snapshot.uz)
    bx = Float64.(snapshot.bx)
    by = Float64.(snapshot.by)
    bz = Float64.(snapshot.bz)
    nx, ny, nz = size(ux)

    rho_mean = mean(ρ)
    umx, umy, umz = mean(ux), mean(uy), mean(uz)
    bmx, bmy, bmz = mean(bx), mean(by), mean(bz)
    B0mag = norm((bmx, bmy, bmz))
    B0mag > 0 || error("Mode decomposition requires a non-zero mean magnetic field")
    b0hat = (bmx / B0mag, bmy / B0mag, bmz / B0mag)
    VA = B0mag / sqrt(rho_mean)
    α = meta.cₛ^2 / VA^2

    uxh = rfft(CuArray(T.(ux .- umx)))
    uyh = rfft(CuArray(T.(uy .- umy)))
    uzh = rfft(CuArray(T.(uz .- umz)))
    bxh = rfft(CuArray(T.(bx .- bmx)))
    byh = rfft(CuArray(T.(by .- bmy)))
    bzh = rfft(CuArray(T.(bz .- bmz)))
    uA1h = zero_hat_like(uxh); uA2h = zero_hat_like(uxh); uA3h = zero_hat_like(uxh)
    uS1h = zero_hat_like(uxh); uS2h = zero_hat_like(uxh); uS3h = zero_hat_like(uxh)
    uF1h = zero_hat_like(uxh); uF2h = zero_hat_like(uxh); uF3h = zero_hat_like(uxh)
    bA1h = zero_hat_like(bxh); bA2h = zero_hat_like(bxh); bA3h = zero_hat_like(bxh)
    bS1h = zero_hat_like(bxh); bS2h = zero_hat_like(bxh); bS3h = zero_hat_like(bxh)
    bF1h = zero_hat_like(bxh); bF2h = zero_hat_like(bxh); bF3h = zero_hat_like(bxh)
    rhoAh = zero_hat_like(uxh)
    rhoSh = zero_hat_like(uxh)
    rhoFh = zero_hat_like(uxh)

    threads = (8, 8, 8)
    blocks = (cld(size(uxh, 1), 8), cld(size(uxh, 2), 8), cld(size(uxh, 3), 8))
    CUDA.@sync @cuda threads = threads blocks = blocks decompose_snapshot_mode_fields_kernel!(
        uA1h, uA2h, uA3h, uS1h, uS2h, uS3h, uF1h, uF2h, uF3h,
        bA1h, bA2h, bA3h, bS1h, bS2h, bS3h, bF1h, bF2h, bF3h,
        rhoSh, rhoFh,
        uxh, uyh, uzh, bxh, byh, bzh,
        T(2π / meta.L), ny, nz, T(b0hat[1]), T(b0hat[2]), T(b0hat[3]),
        T(B0mag), T(rho_mean), T(VA), T(α), T(meta.cₛ), T(1.0e-12),
    )

    kinetic = 0.5 * mean(ρ .* (ux .^ 2 .+ uy .^ 2 .+ uz .^ 2))
    u_rms = kinetic > 0 ? sqrt(2 * kinetic / rho_mean) : 0.0
    inv_vector(h) = (irfft(h[1], nx), irfft(h[2], nx), irfft(h[3], nx))
    return (
        velocity = (alfven = inv_vector((uA1h, uA2h, uA3h)), slow = inv_vector((uS1h, uS2h, uS3h)), fast = inv_vector((uF1h, uF2h, uF3h))),
        magnetic_fluct = (alfven = inv_vector((bA1h, bA2h, bA3h)), slow = inv_vector((bS1h, bS2h, bS3h)), fast = inv_vector((bF1h, bF2h, bF3h))),
        density_fluct = (alfven = irfft(rhoAh, nx), slow = irfft(rhoSh, nx), fast = irfft(rhoFh, nx)),
        rho_mean = rho_mean,
        velocity_mean = (umx, umy, umz),
        B0 = (bmx, bmy, bmz),
        B0mag = B0mag,
        VA = VA,
        alpha = α,
        u_rms = u_rms,
        Mₛ = u_rms / meta.cₛ,
        beta = 2 * rho_mean * meta.cₛ^2 / B0mag^2,
        time = snapshot.time,
    )
end
