import java.util.Arrays;

/** Immutable integer array used by compiled Funny programs. */
public final class ImmutableIntArray {
    private final int[] data;

    private ImmutableIntArray(int[] data, boolean trusted) {
        this.data = trusted ? data : data.clone();
    }

    public int length() { return data.length; }

    public int get(int idx) { return data[idx]; }

    public ImmutableIntArray with(int idx, int value) {
        int[] copy = data.clone();
        copy[idx] = value;
        return new ImmutableIntArray(copy, true);
    }

    public static ImmutableIntArray of(int... elems) {
        return new ImmutableIntArray(elems.clone(), true);
    }

    public static ImmutableIntArray copyOf(int[] src) {
        return new ImmutableIntArray(src.clone(), true);
    }

    public int[] toArray() { return data.clone(); }

    @Override public String toString() { return Arrays.toString(data); }
}
